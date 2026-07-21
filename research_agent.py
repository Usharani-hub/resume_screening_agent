from openai import OpenAI

# Replace with your API key
client = OpenAI(api_key="YOUR_API_KEY")

SYSTEM_PROMPT = """
You are a Research AI Agent.

Your job is to:
1. Explain the topic.
2. Give key points.
3. Mention advantages.
4. Mention disadvantages.
5. Mention applications.
6. Conclude with a short summary.

Keep the response clear and well structured.
"""

def research(topic):
    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Research about: {topic}"}
        ]
    )

    return response.choices[0].message.content


def main():
    print("===== AI Research Agent =====")

    while True:
        topic = input("\nEnter a research topic (or type 'exit'): ")

        if topic.lower() == "exit":
            print("Goodbye!")
            break

        result = research("AI agent")

        print("\nResearch Report\n")
        print(result)
        print("-" * 60)


if __name__ == "__main__":
    main()