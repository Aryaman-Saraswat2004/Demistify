import requests
import json
import os

from dotenv import load_dotenv
load_dotenv()

# summary_cache = {}

def summarize_concept(chunks, label=None, concept_id=None, force=False):
    # if concept_id and not force and concept_id in summary_cache:
    #     return summary_cache[concept_id]
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
    if not OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY environment variable not set")

    joined = "\n\n".join(c["chunk_meta"]["content"] for c in chunks[:10])  # truncate to top 10 for safety

    prompt = (
    "You are a senior software engineer and technical writer.\n"
    "Your task is to read the following code and documentation chunks, "
    "then produce a clear and concise explanation of:\n"
    "1. What the code does (step-by-step if needed).\n"
    "2. The core concept, pattern, or functionality it represents.\n"
    "3. Any important interactions between components or functions.\n\n"
    "Guidelines:\n"
    "- Base your explanation ONLY on the provided chunks.\n"
    "- If multiple chunks are related, explain how they fit together.\n"
    "- Focus on clarity and correctness; avoid unnecessary speculation.\n"
    "- Keep the explanation concise but informative.\n\n"
    "Here are the provided chunks:\n\n"
    f"{joined}\n\n"
    "Now, provide your explanation:"
)


    models_to_try = [
        "inclusionai/ling-3.0-flash:free",
        "google/gemma-4-31b-it:free",
        "nvidia/nemotron-3-nano-30b-a3b:free"
    ]

    explanation = "Could not generate explanation."

    for model_name in models_to_try:
        try:
            response = requests.post(
                url="https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json"
                },
                data=json.dumps({
                    "model": model_name,
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ]
                }),
                timeout=25
            )

            if response.status_code == 200:
                res_data = response.json()
                if "choices" in res_data and len(res_data["choices"]) > 0:
                    explanation = res_data["choices"][0]["message"]["content"]
                    break
            else:
                print(f"[WARN] OpenRouter model {model_name} failed with status {response.status_code}: {response.text[:150]}")
        except Exception as e:
            print(f"[ERROR] Request to {model_name} failed: {e}")
    # if concept_id:
    #     summary_cache[concept_id] = explanation
    return explanation
