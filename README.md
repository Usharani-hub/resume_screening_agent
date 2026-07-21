# Resume Screening Agent

Ranks a folder of resumes against a job description and outputs a scored,
ordered shortlist with a plain-English reason for every candidate's score.

Built for the Rooman Technologies 24-Hour AI Agent Challenge (Resume
Screening Agent brief).

---

## What it does

1. **Input**: a job description (`.txt`) and a folder of resumes (`.txt`,
   `.pdf`, or `.docx`).
2. **Think**: for each resume, it
   - computes a **TF-IDF + cosine similarity** score against the JD (real
     computation, not a guess),
   - extracts which JD-relevant skills are present/missing (keyword +
     synonym matching, derived dynamically from the JD),
   - detects years of experience (explicit "X years" mentions and date
     ranges like `2019-2021`),
   - detects highest education level.
3. **Act**: combines these signals into a single weighted 0-100 score.
4. **Output**: prints a ranked shortlist to the console and writes
   `output/ranked_candidates.csv` and `output/ranked_candidates.json`.

No LLM API key is required — the relevance score is computed with classic,
local NLP (scikit-learn's TF-IDF vectorizer + cosine similarity), so the
agent is deterministic, free, and fast to run.

---

## Install

```bash
git clone <this-repo-url>
cd resume-screening-agent
python3 -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

No API keys to configure — this agent has no external dependencies beyond
the Python packages above.

---

## Run

Using the included sample data (1 job description + 12 sample resumes):

```bash
python3 resume_agent.py
```

Using your own data:

```bash
python3 resume_agent.py --jd path/to/job_description.txt --resumes path/to/resumes_folder --out my_output
```

This prints a ranked shortlist to your terminal and writes:
- `output/ranked_candidates.csv`
- `output/ranked_candidates.json`

Example console output (truncated):

```
#1  Priya Sharma  —  Score: 47.8/100
     File: resume_01_priya_sharma.txt
     TF-IDF similarity to JD: 22%. Matched 13/19 JD-relevant skills
     (python, sql, machine learning, pandas, numpy, scikit-learn,
     tensorflow, pytorch, tableau, aws, statistics, mlops, communication).
     Missing: deep learning, power bi, gcp, azure, nlp, computer vision.
     7 years experience detected (JD asks for 3+).
     Highest education detected: Master's.
```

---

## Design choices

**Scoring method — TF-IDF + cosine similarity, not embeddings/an LLM call.**
I chose classic NLP over an embeddings API or LLM-as-judge for three reasons:
it needs zero API keys (so any reviewer can run it in under a minute), it's
fully deterministic (same input → same output, every time, which matters for
something as consequential as candidate ranking), and it's fast enough to
score hundreds of resumes locally with no rate limits or cost. The tradeoff
is that TF-IDF is a bag-of-words method — it won't understand that "led a
team that shipped ML models" is semantically close to "machine learning
leadership experience" the way an embedding model would. See "What I'd
improve" below.

**Final score = weighted blend of three signals**, not similarity alone:
- `0.55` × TF-IDF similarity — overall topical closeness to the JD
- `0.30` × skill match ratio — the fraction of JD-relevant skills the resume
  explicitly mentions (skills are derived dynamically per-JD from a keyword/
  synonym vocabulary, not hard-coded to one job)
- `0.15` × experience score — years of experience relative to the JD's
  stated requirement, capped at 1.0 so a 20-year veteran doesn't
  automatically outrank someone who simply matches better

Pure similarity alone tends to reward resumes that are wordy or use similar
phrasing to the JD without necessarily having the right skills, so blending
in an explicit skill-match signal makes the ranking more robust and more
explainable to a human reviewer.

**Skill vocabulary is JD-aware.** `extract_skills_from_jd()` filters a
~20-term skill/synonym dictionary down to only the skills actually mentioned
in the JD, so the same script works reasonably well on a different job
description without code changes (e.g., pointing it at a frontend-developer
JD would surface React/TypeScript-relevant resumes instead).

**Experience extraction uses two signals and takes the max**: explicit "X
years" mentions, and a fallback that sums date ranges like `(2019-2021)`
found in the experience section. This catches both resumes that state
experience explicitly and those that only list job date ranges.

---

## Known limitations / what I'd improve with more time

- **Bag-of-words, not semantic.** TF-IDF won't catch true synonyms/paraphrases
  it hasn't seen exact tokens for (e.g., "shipped models to prod" vs. "model
  deployment"). With more time I'd add an optional embeddings-based similarity
  mode (e.g., `sentence-transformers`) as a second, blendable signal —
  keeping TF-IDF as the free/offline default and embeddings as an opt-in for
  reviewers who do have API access.
- **Skill vocabulary is a fixed dictionary.** It covers common data/ML/tech
  skills well but would need extension for very different job families
  (e.g., legal, sales-heavy roles). A more general version would extract
  candidate skill phrases directly from the JD using noun-phrase chunking
  instead of a hand-maintained dictionary.
- **PDF extraction quality varies.** Scanned/image-based PDFs (no embedded
  text layer) will extract as empty text; a production version would add
  OCR fallback (e.g., `pytesseract`) for those.
- **Name detection is heuristic** (first short, non-numeric line of the
  resume). Works well for the sample resumes but could misfire on resumes
  with a header/logo line before the name.
- **No bias auditing.** For a production hiring tool, I'd want to test the
  scorer for adverse impact across demographic groups and consider
  redacting names/schools before scoring to reduce bias — out of scope for
  a 24-hour build but a real concern for anything actually used in hiring.

---

## Project structure

```
resume-screening-agent/
├── resume_agent.py              # the agent (single file, ~250 lines)
├── requirements.txt
├── README.md
├── sample_data/
│   ├── job_description.txt      # sample JD (Data Scientist, mid-level)
│   └── resumes/                 # 12 sample resumes (.txt), varied fit
└── output/
    ├── ranked_candidates.csv    # generated on run
    └── ranked_candidates.json   # generated on run
```

---

## Test coverage

Run against the included 12 sample resumes (a deliberate mix: 5 strong data
science fits, 2 adjacent/partial fits — business analyst, data analyst — and
5 clearly unrelated roles — frontend dev, sales, IT support, junior backend).
The agent correctly ranks all 5 strong data-science candidates in the top 6
and all 5 unrelated-role candidates in the bottom 5, which is the expected
behavior for a working relevance ranker.
