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


    # Ordered by measured latency *on a realistic prompt*, which is not the
    # same thing as latency on a toy one and is the only measurement that
    # matters here. Timed against ~1,500 input tokens (10 retrieved chunks —
    # i.e. an ordinary node click):
    #
    #   inclusionai/ling-3.0-flash:free               4.0–5.0s   <- primary
    #   nvidia/nemotron-3-nano-30b-a3b:free           7.5–12.7s
    #   nvidia/…-omni-30b-a3b-reasoning:free          40.5s
    #
    # The reasoning model used to be first: on a short test prompt it answers
    # in ~2s, which is how it earned that slot. On a real one it needs 40s, so
    # it burned the entire timeout on *every* cold node click before falling
    # through — a measured 14.8s of dead air on the one interaction the whole
    # demo is built around. It stays as a last resort, not a first choice.
    #
    # These are all $0/token free-tier endpoints, so latency varies with load;
    # the null-content guard below matters more than the exact ordering.
    models_to_try = [
        "inclusionai/ling-3.0-flash:free",
        "nvidia/nemotron-3-nano-30b-a3b:free",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    ]

    # Doing two jobs. Latency: uncapped, these models happily emit 16k+
    # characters and take proportionally longer to do it. Readability: the
    # result renders in a 384px side panel, where a wall of text is worse than
    # a paragraph even when it costs nothing.
    #
    # Not lower than this, though — reasoning models bill hidden reasoning
    # tokens against the same budget, so a tight cap gets spent thinking with
    # nothing left over to answer with. Verified: ling-3.0-flash at
    # max_tokens=500 returns HTTP 200 with `content: null`; at 1200 it returns
    # 2.5–3.6k characters of real explanation.
    MAX_TOKENS = 1200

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
                    ],
                    "max_tokens": MAX_TOKENS
                }),
                # Guards the demo path: worst case is this number times the
                # number of models tried. The primary model answers in 4-5s on
                # a real prompt, so 12s is ~2.5x headroom for free-tier load
                # variance without letting a single stalled model eat the room.
                timeout=12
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
