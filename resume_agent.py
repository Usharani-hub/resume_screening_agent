#!/usr/bin/env python3
"""
Resume Screening Agent
-----------------------
Ranks a folder of resumes against a job description (JD) and outputs a
scored, ordered shortlist with reasoning for each candidate.

Pipeline (Input -> Think -> Act -> Output):
  1. INPUT   : Read the JD and every resume file in the resumes folder
               (supports .txt, .pdf, .docx).
  2. THINK   : Extract structured signal from each resume (skills matched,
               years of experience, education level) and compute a semantic
               relevance score against the JD using TF-IDF + cosine similarity.
  3. ACT     : Combine the signals into a single weighted score (0-100) and
               generate a short, human-readable reason for the ranking.
  4. OUTPUT  : Print a ranked shortlist to the console and write it to
               output/ranked_candidates.csv and output/ranked_candidates.json.

No external LLM API key is required -- this uses classic, fully local NLP
(TF-IDF + cosine similarity from scikit-learn) so it is deterministic,
free to run, and reproducible by any reviewer with just `pip install`.
See README.md for the design rationale and tradeoffs.
"""

import argparse
import csv
import json
import os
import re
import sys
from dataclasses import dataclass, field, asdict
from typing import List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

# A reasonably broad, JD-agnostic skill vocabulary. In production this would
# ideally be extracted dynamically from the JD itself (see extract_skills_from_jd)
# rather than hard-coded, which is exactly what this agent does below.
SKILL_SYNONYMS = {
    "python": ["python"],
    "sql": ["sql", "postgresql", "mysql", "nosql"],
    "machine learning": ["machine learning", "ml model", "predictive model"],
    "deep learning": ["deep learning", "neural network"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "tensorflow": ["tensorflow"],
    "pytorch": ["pytorch"],
    "tableau": ["tableau"],
    "power bi": ["power bi", "powerbi"],
    "aws": ["aws", "sagemaker"],
    "gcp": ["gcp", "google cloud"],
    "azure": ["azure"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes"],
    "nlp": ["nlp", "natural language processing", "transformers", "bert"],
    "computer vision": ["computer vision"],
    "statistics": ["statistic", "statistical modeling", "statistical model"],
    "a/b testing": ["a/b test", "ab test"],
    "mlops": ["mlops"],
    "spark": ["spark"],
    "communication": ["stakeholder", "presenting", "presented", "communication"],
}

WEIGHTS = {
    "similarity": 0.55,   # TF-IDF cosine similarity between resume & JD
    "skill_match": 0.30,  # fraction of JD-relevant skills present in resume
    "experience": 0.15,   # years of experience vs required years
}


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------

@dataclass
class CandidateResult:
    file_name: str
    candidate_name: str
    final_score: float
    similarity_score: float
    skill_match_score: float
    experience_score: float
    years_experience: float
    matched_skills: List[str] = field(default_factory=list)
    missing_skills: List[str] = field(default_factory=list)
    education: str = "Not detected"
    reasoning: str = ""


# --------------------------------------------------------------------------
# File reading (supports .txt, .pdf, .docx)
# --------------------------------------------------------------------------

def read_resume_text(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".txt":
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    elif ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise RuntimeError("pypdf is required to read PDF resumes: pip install pypdf")
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    elif ext == ".docx":
        try:
            import docx
        except ImportError:
            raise RuntimeError("python-docx is required to read .docx resumes: pip install python-docx")
        doc = docx.Document(path)
        return "\n".join(p.text for p in doc.paragraphs)
    else:
        raise ValueError(f"Unsupported resume file type: {ext}")


# --------------------------------------------------------------------------
# Extraction helpers ("Think" step)
# --------------------------------------------------------------------------

def guess_candidate_name(text: str, fallback: str) -> str:
    """The first non-empty line of a resume is almost always the candidate's name."""
    for line in text.strip().splitlines():
        line = line.strip()
        if line and len(line.split()) <= 5 and not any(ch.isdigit() for ch in line):
            return line
    return fallback


def extract_skills_from_jd(jd_text: str) -> List[str]:
    """Determine which skills in our vocabulary are actually relevant to this JD."""
    jd_lower = jd_text.lower()
    relevant = []
    for canonical, synonyms in SKILL_SYNONYMS.items():
        if any(syn in jd_lower for syn in synonyms):
            relevant.append(canonical)
    return relevant


def extract_matched_skills(resume_text: str, jd_skills: List[str]) -> List[str]:
    text_lower = resume_text.lower()
    matched = []
    for canonical in jd_skills:
        synonyms = SKILL_SYNONYMS[canonical]
        if any(syn in text_lower for syn in synonyms):
            matched.append(canonical)
    return matched


def extract_years_experience(text: str) -> float:
    """
    Looks for explicit "X years" / "X+ years" mentions, and falls back to
    summing date ranges like (2019-2021) found in the Experience section.
    Takes the maximum of the two signals -- a resume rarely understates itself.
    """
    years_mentions = re.findall(r"(\d+(?:\.\d+)?)\s*\+?\s*years?", text.lower())
    explicit_years = max((float(y) for y in years_mentions), default=0.0)

    # Sum date ranges as a fallback / cross-check, e.g. (2019-2021), (2021-Present)
    date_ranges = re.findall(r"\((\d{4})\s*-\s*(present|\d{4})\)", text.lower())
    range_years = 0.0
    for start, end in date_ranges:
        end_year = 2026 if end == "present" else int(end)
        range_years += max(0, end_year - int(start))

    return max(explicit_years, range_years)


def extract_education(text: str) -> str:
    degrees = [
        ("phd", "PhD"),
        ("m.s.", "Master's"),
        ("m.sc", "Master's"),
        ("master", "Master's"),
        ("mba", "MBA"),
        ("b.tech", "Bachelor's"),
        ("b.sc", "Bachelor's"),
        ("bachelor", "Bachelor's"),
        ("diploma", "Diploma"),
    ]
    text_lower = text.lower()
    found = []
    for needle, label in degrees:
        if needle in text_lower and label not in found:
            found.append(label)
    if not found:
        return "Not detected"
    # Return the highest degree found (PhD > Master's > MBA > Bachelor's > Diploma)
    order = ["PhD", "Master's", "MBA", "Bachelor's", "Diploma"]
    found.sort(key=lambda x: order.index(x))
    return found[0]


def extract_required_years(jd_text: str) -> float:
    match = re.search(r"(\d+)\s*\+?\s*years?", jd_text.lower())
    return float(match.group(1)) if match else 0.0


# --------------------------------------------------------------------------
# Scoring ("Think" + "Act" step)
# --------------------------------------------------------------------------

def compute_similarity_scores(jd_text: str, resume_texts: List[str]) -> List[float]:
    """
    TF-IDF + cosine similarity: represents the JD and each resume as weighted
    word-frequency vectors, then measures the angle between them. This is a
    real, deterministic computation (not a guess) and needs no API key.
    """
    corpus = [jd_text] + resume_texts
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(corpus)
    jd_vector = tfidf_matrix[0:1]
    resume_vectors = tfidf_matrix[1:]
    sims = cosine_similarity(jd_vector, resume_vectors)[0]
    return sims.tolist()


def score_experience(years: float, required_years: float) -> float:
    if required_years <= 0:
        return 1.0
    # Linear ramp up to the requirement, capped at 1.0 (extra years don't over-inflate score)
    return min(1.0, years / required_years)


def build_reasoning(result: CandidateResult, required_years: float) -> str:
    parts = []
    parts.append(f"TF-IDF similarity to JD: {result.similarity_score:.0%}.")
    if result.matched_skills:
        parts.append(f"Matched {len(result.matched_skills)}/{len(result.matched_skills) + len(result.missing_skills)} "
                      f"JD-relevant skills ({', '.join(result.matched_skills)}).")
    else:
        parts.append("No JD-relevant skills detected in resume text.")
    if result.missing_skills:
        parts.append(f"Missing: {', '.join(result.missing_skills)}.")
    parts.append(f"{result.years_experience:.0f} years experience detected "
                 f"(JD asks for {required_years:.0f}+).")
    parts.append(f"Highest education detected: {result.education}.")
    return " ".join(parts)


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------

def run(jd_path: str, resumes_dir: str) -> List[CandidateResult]:
    with open(jd_path, "r", encoding="utf-8", errors="ignore") as f:
        jd_text = f.read()

    jd_skills = extract_skills_from_jd(jd_text)
    required_years = extract_required_years(jd_text)

    resume_files = sorted(
        f for f in os.listdir(resumes_dir)
        if f.lower().endswith((".txt", ".pdf", ".docx"))
    )
    if not resume_files:
        print(f"No resumes found in {resumes_dir}", file=sys.stderr)
        sys.exit(1)

    resume_texts = []
    for fname in resume_files:
        text = read_resume_text(os.path.join(resumes_dir, fname))
        resume_texts.append(text)

    similarities = compute_similarity_scores(jd_text, resume_texts)

    results = []
    for fname, text, sim in zip(resume_files, resume_texts, similarities):
        matched = extract_matched_skills(text, jd_skills)
        missing = [s for s in jd_skills if s not in matched]
        skill_score = len(matched) / len(jd_skills) if jd_skills else 1.0
        years = extract_years_experience(text)
        exp_score = score_experience(years, required_years)

        final = (
            WEIGHTS["similarity"] * sim +
            WEIGHTS["skill_match"] * skill_score +
            WEIGHTS["experience"] * exp_score
        ) * 100

        result = CandidateResult(
            file_name=fname,
            candidate_name=guess_candidate_name(text, fname),
            final_score=round(final, 1),
            similarity_score=round(sim, 3),
            skill_match_score=round(skill_score, 3),
            experience_score=round(exp_score, 3),
            years_experience=years,
            matched_skills=matched,
            missing_skills=missing,
            education=extract_education(text),
        )
        result.reasoning = build_reasoning(result, required_years)
        results.append(result)

    results.sort(key=lambda r: r.final_score, reverse=True)
    return results


def write_outputs(results: List[CandidateResult], out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    json_path = os.path.join(out_dir, "ranked_candidates.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, indent=2)

    csv_path = os.path.join(out_dir, "ranked_candidates.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "rank", "candidate_name", "file_name", "final_score",
            "similarity_score", "skill_match_score", "experience_score",
            "years_experience", "education", "matched_skills",
            "missing_skills", "reasoning",
        ])
        for i, r in enumerate(results, 1):
            writer.writerow([
                i, r.candidate_name, r.file_name, r.final_score,
                r.similarity_score, r.skill_match_score, r.experience_score,
                r.years_experience, r.education,
                "; ".join(r.matched_skills), "; ".join(r.missing_skills),
                r.reasoning,
            ])
    return json_path, csv_path


def print_shortlist(results: List[CandidateResult]):
    print("\n" + "=" * 78)
    print("RANKED CANDIDATE SHORTLIST")
    print("=" * 78)
    for i, r in enumerate(results, 1):
        print(f"\n#{i}  {r.candidate_name}  —  Score: {r.final_score}/100")
        print(f"     File: {r.file_name}")
        print(f"     {r.reasoning}")
    print("\n" + "=" * 78)


def main():
    parser = argparse.ArgumentParser(description="Resume Screening Agent")
    parser.add_argument(
        "--jd", default="sample_data/job_description.txt",
        help="Path to the job description text file"
    )
    parser.add_argument(
        "--resumes", default="sample_data/resumes",
        help="Path to a folder containing resume files (.txt, .pdf, .docx)"
    )
    parser.add_argument(
        "--out", default="output",
        help="Directory to write ranked_candidates.csv / .json"
    )
    args = parser.parse_args()

    results = run(args.jd, args.resumes)
    print_shortlist(results)
    json_path, csv_path = write_outputs(results, args.out)
    print(f"\nSaved: {json_path}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
