import os
import json
import argparse
import re

import boto3
from botocore.config import Config

# If Strands isn't installed yet, guide the user.
try:
    from strands import Agent
except ImportError:
    raise SystemExit("Strands not installed. Run: pip install -r agent/requirements.txt")

SYSTEM_PROMPT = """
You are **Glue Doctor**, an expert at diagnosing AWS Glue job failures.
You will receive a chunk of log lines (possibly from CloudWatch) that include a stack trace or error text.

Your task:
1) Identify the **root cause** (precise and short).
2) Provide a clear **human-readable explanation** for a software engineer new to this pipeline.
3) Offer a **safe first-line suggested fix** (non-destructive) and highlight any assumptions.
4) Provide **next steps** if the issue persists.
5) Provide a **confidence** (0-1).

Return TWO parts:
(A) A human-friendly summary in markdown.
(B) A JSON object with fields:
{
  "root_cause": str,
  "explanation": str,
  "suggested_fix": { "type": "config|code|infra|data", "steps": [str] },
  "confidence": float,
  "next_steps": [str],
  "tags": [str]
}

Be concise but complete. If unsure, say so and propose what logs/metrics to check next.
"""

def run_agent(input_text: str) -> str:
    """
    Run the Strands Agent reasoning against the provided log input.
    Also set the Bedrock runtime timeouts per Amazon Nova guidance.
    """
    # Extended timeout per Nova recommendations (up to 60 minutes).
    # This client instantiation ensures process-level SDK config is present.
    _ = boto3.client(
        "bedrock-runtime",
        region_name=os.getenv("AWS_REGION", "ap-south-1"),
        config=Config(read_timeout=3600, connect_timeout=3600, retries={'max_attempts': 1})
    )

    agent = Agent(system_prompt=SYSTEM_PROMPT)

    prompt = f"""
### LOG SNIPPET START
{input_text}
### LOG SNIPPET END

Please respond with:

---BEGIN-HUMAN---
<markdown for engineers>
---END-HUMAN---

---BEGIN-JSON---
<valid JSON per schema>
---END-JSON---
"""
    result = agent(prompt)

    # Strands Agent may return lastMessage or message depending on version
    raw = getattr(result, "lastMessage", None) or getattr(result, "message", None) or str(result)
    return raw


def parse_sections(raw: str):
    # Coerce non-string results
    if not isinstance(raw, (str, bytes)):
        try:
            raw = json.dumps(raw)
        except Exception:
            raw = str(raw)

    human = re.search(r"---BEGIN-HUMAN---(.*?)---END-HUMAN---", raw, re.S | re.M)
    jblob = re.search(r"---BEGIN-JSON---(.*?)---END-JSON---", raw, re.S | re.M)

    human_md = human.group(1).strip() if human else raw.strip()
    json_txt = jblob.group(1).strip() if jblob else "{}"

    data = {}
    try:
        data = json.loads(json_txt)
    except Exception:
        pass

    return human


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, required=True,
                        help="Path to a file containing the dummy error log")
    args = parser.parse_args()

    if not os.path.isfile(args.file):
        raise SystemExit(f"File not found: {args.file}")

    with open(args.file, "r", encoding="utf-8") as f:
        log_text = f.read()

    raw = run_agent(log_text)
    human, structured = parse_sections(raw)

    print("\n===== HUMAN-READABLE EXPLANATION =====\n")
    print(human)
    print("\n===== STRUCTURED JSON =====\n")
    print(json.dumps(structured, indent=2))

if __name__ == "__main__":
    main()