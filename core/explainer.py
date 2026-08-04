import requests
import json
import os
import logging

from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger(__name__)

# concept_id -> explanation. Node explanations don't change unless the
# underlying chunks do, so a plain in-memory cache is enough to avoid paying
# the OpenRouter round-trip again every time a node is re-clicked.
summary_cache = {}

def summarize_concept(chunks, label=None, concept_id=None, force=False):
    if concept_id and not force and concept_id in summary_cache:
        return summary_cache[concept_id]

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


    # Ordered fastest-and-most-reliable first, based on live testing against
    # OpenRouter's actual catalog and completions endpoint (not just whether
    # the id resolves — several free/reasoning models return HTTP 200 with a
    # null `content` when they spend their whole budget on hidden reasoning
    # tokens, which is a silent failure the status-code check alone misses).
    # All three are $0/token and returned real text within ~1.5-4.5s.
    models_to_try = [
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
        "inclusionai/ling-3.0-flash:free",
        "nvidia/nemotron-3-nano-30b-a3b:free",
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
                # Guards the demo path: 3 dead-air timeouts in a row would be
                # 3x this number. Every model above responds in under 5s when
                # healthy, so this is generous headroom, not a tight budget.
                timeout=10
            )

            if response.status_code == 200:
                res_data = response.json()
                if res_data.get("choices"):
                    content = res_data["choices"][0]["message"].get("content")
                    # A 200 with null/empty content happens when a reasoning
                    # model exhausts its budget before emitting a final
                    # answer. Treat it as a failure and try the next model
                    # rather than "succeeding" with nothing to show.
                    if content:
                        explanation = content
                        break
                    logger.warning(f"OpenRouter model {model_name} returned empty content, trying next.")
            else:
                logger.warning(f"OpenRouter model {model_name} failed with status {response.status_code}: {response.text[:150]}")
        except Exception as e:
            logger.error(f"Request to {model_name} failed: {e}")

    # Only cache real successes — caching the fallback string would make a
    # transient failure (e.g. every model rate-limited at once) permanent
    # for that concept until the process restarts.
    if concept_id and explanation != "Could not generate explanation.":
        summary_cache[concept_id] = explanation
    return explanation
