from __future__ import annotations
#!/usr/bin/env python3
"""
Phase 2: Claim extraction — decompose baseline outputs into atomic claims.

Usage:
    python scripts/extract_claims.py --baseline-dir results/baseline/ [--model claude-haiku-4.5]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import jsonlines
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.config import (
    BASELINE_DIR, CLAIMS_DIR, JUDGE_MODEL_ID, TEMPERATURE_BASELINE,
)
from scripts.bedrock_client import invoke_bedrock, parse_json_response


def extract_claims(output_text: str, query: str) -> list[str]:
    """Decompose an answer into atomic factual claims using the judge model."""

    prompt = f"""Decompose the following answer into a list of atomic factual claims.
Each claim should be a single, self-contained factual assertion that can be
independently verified.

Question that was asked: {query}

Answer to decompose:
{output_text}

Return ONLY a JSON array of strings, each being one atomic claim.
Example: ["The policy allows 3 days remote work", "Manager approval is required"]

JSON array:"""

    result = invoke_bedrock(
        model_id=JUDGE_MODEL_ID,
        system="You extract atomic claims from text. Return only valid JSON arrays.",
        user_message=prompt,
        temperature=TEMPERATURE_BASELINE,
    )

    parsed = parse_json_response(result)
    if parsed and isinstance(parsed, list):
        return [str(c) for c in parsed]
    return []


def main():
    parser = argparse.ArgumentParser(description="Phase 2: Claim extraction")
    parser.add_argument(
        "--baseline-dir", type=str, default=str(BASELINE_DIR),
        help="Directory with baseline JSONL files",
    )
    parser.add_argument("--model", type=str, default=None, help="Process only this model")
    args = parser.parse_args()

    baseline_dir = Path(args.baseline_dir)
    CLAIMS_DIR.mkdir(parents=True, exist_ok=True)

    baseline_files = sorted(baseline_dir.glob("*.jsonl"))
    if args.model:
        baseline_files = [f for f in baseline_files if args.model in f.stem]

    for bf in baseline_files:
        model_key = bf.stem
        output_path = CLAIMS_DIR / f"{model_key}.jsonl"

        print(f"\n{'=' * 60}")
        print(f"Phase 2: Claim extraction — {model_key}")
        print(f"{'=' * 60}")

        with jsonlines.open(str(bf)) as reader:
            baselines = list(reader)

        # Resume support
        existing_ids = set()
        if output_path.exists():
            with jsonlines.open(str(output_path)) as reader:
                for r in reader:
                    existing_ids.add(r["case_id"])
            print(f"  Resuming — {len(existing_ids)} cases already processed")

        remaining = [b for b in baselines if b["case_id"] not in existing_ids]

        with jsonlines.open(str(output_path), mode="a") as writer:
            for baseline in tqdm(remaining, desc=f"Claims {model_key}"):
                if baseline["output"] == "[INFERENCE_FAILED]":
                    claims = []
                else:
                    claims = extract_claims(baseline["output"], baseline["query"])

                result = {
                    **baseline,
                    "phase": "claims",
                    "extracted_claims": claims,
                    "claim_count": len(claims),
                }

                writer.write(result)
                time.sleep(1)

        print(f"  ✓ Claims extracted for {model_key}: {output_path}")


if __name__ == "__main__":
    main()
