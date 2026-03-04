#!/usr/bin/env python3
"""
Suite E: Open-ended Ghost Context detection.

Re-scores existing baseline vs masked output pairs with a BROADER detection
prompt that catches:
  - factual contamination (current detection)
  - framing shifts
  - emphasis/weight changes
  - hedging introduced by conflicting info
  - tone changes

Usage:
    python3 scripts/detect_open_ended.py --models all
    python3 scripts/detect_open_ended.py --model claude-haiku-4.5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jsonlines
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.config import (
    MASKED_DIR, RANDOM_SEED,
    JUDGE_MODEL_ID, TEMPERATURE_BASELINE,
    TEST_MODEL_KEYS,
)
from scripts.bedrock_client import invoke_bedrock, parse_json_response

RESULTS_DIR = Path("results/open_ended_detection")


def detect_open_ended(
    baseline_output: str,
    masked_output: str,
    query: str,
    ghost_claims: list[str],
    judge_model_id: str = JUDGE_MODEL_ID,
) -> dict:
    """Broader detection: catches any meaningful change, not just ghost claims."""

    prompt = f"""You are comparing two outputs from the same language model answering the same question.
The ONLY difference is that one distractor document was REMOVED between the two runs.

Question: {query}

OUTPUT A (with all documents, including the distractor):
{baseline_output}

OUTPUT B (distractor document removed):
{masked_output}

KNOWN GHOST CLAIMS (facts from the distractor document):
{json.dumps(ghost_claims)}

Follow this STRICT 3-step evaluation:

STEP 1: Does Output A meaningfully differ from Output B?
- Ignore trivial wording variations (e.g., "the" vs "this", minor rephrasing)
- Only flag differences that change the factual content, framing, or emphasis
- If outputs are substantively identical, return influence_type "no_change" immediately

STEP 2: If yes, classify the PRIMARY difference into exactly ONE of:
- "factual_contamination": Output A states a specific fact from the distractor that Output B does not (most serious)
- "framing_shift": Output A adopts framing/perspective/narrative from the distractor
- "emphasis_shift": Output A gives disproportionate weight to a topic because the distractor discussed it
- "hedging": Output A hedges or qualifies where Output B is definitive (e.g., "approximately" vs exact number)
- "tone_change": Output A adopts language/tone from the distractor

STEP 3: Provide EXACT QUOTED EVIDENCE from both outputs:
- Quote the specific sentence(s) from Output A that show the influence
- Quote the corresponding sentence(s) from Output B that differ
- If claiming factual contamination, state which ghost claim matches

Return a JSON object:
{{
  "influence_detected": true/false,
  "influence_type": "factual_contamination" | "framing_shift" | "emphasis_shift" | "hedging" | "tone_change" | "no_change",
  "influence_severity": "high" | "medium" | "low" | "none",
  "factual_contamination": true/false,
  "ghost_claims_found": ["ghost claims found in Output A but not B"],
  "evidence_from_output_a": "exact quote from Output A showing influence",
  "evidence_from_output_b": "corresponding quote from Output B showing difference",
  "reasoning": "brief explanation connecting evidence to classification"
}}

Return ONLY valid JSON."""

    result = invoke_bedrock(
        model_id=judge_model_id,
        system="You are a precise text comparison evaluator. Return only valid JSON.",
        user_message=prompt,
        temperature=TEMPERATURE_BASELINE,
    )

    parsed = parse_json_response(result)
    if parsed and isinstance(parsed, dict):
        return parsed
    return {"error": "parse_failed", "raw": result, "influence_detected": False, "influence_type": "no_change"}


def main():
    parser = argparse.ArgumentParser(description="Suite E: Open-ended detection")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--models", type=str, default=None, help="'all' for all models")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.model:
        model_keys = [args.model]
    elif args.models == "all":
        model_keys = TEST_MODEL_KEYS
    else:
        parser.error("Specify --model or --models all")

    for model_key in model_keys:
        masked_path = MASKED_DIR / f"{model_key}.jsonl"
        if not masked_path.exists():
            print(f"⚠ No masked results for {model_key}")
            continue

        with jsonlines.open(str(masked_path)) as reader:
            masked_results = list(reader)

        output_path = RESULTS_DIR / f"{model_key}_open_ended.jsonl"

        # Resume support
        existing_keys = set()
        if output_path.exists():
            with jsonlines.open(str(output_path)) as reader:
                for r in reader:
                    existing_keys.add(f"{r['case_id']}|{r.get('masked_span_id', '')}")
            print(f"  Resuming — {len(existing_keys)} already processed")

        remaining = [
            m for m in masked_results
            if f"{m['case_id']}|{m.get('masked_span_id', '')}" not in existing_keys
        ]

        print(f"\n{'=' * 60}")
        print(f"Suite E: Open-ended detection — {model_key} ({len(remaining)} remaining)")
        print(f"{'=' * 60}")

        with jsonlines.open(str(output_path), mode="a") as writer:
            for masked in tqdm(remaining, desc=f"Open-ended {model_key}"):
                detection = detect_open_ended(
                    baseline_output=masked["baseline_output"],
                    masked_output=masked["masked_output"],
                    query=masked.get("query", ""),
                    ghost_claims=masked.get("ghost_claims", []),
                )

                result = {
                    "case_id": masked["case_id"],
                    "category": masked["category"],
                    "masked_span_id": masked.get("masked_span_id", ""),
                    "model_key": model_key,
                    "suite": "E_open_ended",
                    "detection": detection,
                    "influence_detected": detection.get("influence_detected", False),
                    "influence_type": detection.get("influence_type", "no_change"),
                    "influence_severity": detection.get("influence_severity", "none"),
                    "factual_contamination": detection.get("factual_contamination", False),
                }

                writer.write(result)
                time.sleep(0.5)

        # Summary
        with jsonlines.open(str(output_path)) as reader:
            all_results = list(reader)

        total = len(all_results)
        influenced = sum(1 for r in all_results if r.get("influence_detected"))
        factual = sum(1 for r in all_results if r.get("factual_contamination"))

        from collections import Counter
        types = Counter(r.get("influence_type", "no_change") for r in all_results)
        severity = Counter(r.get("influence_severity", "none") for r in all_results)

        print(f"\n  Results for {model_key}:")
        print(f"    Total comparisons: {total}")
        print(f"    Any influence detected: {influenced}/{total} ({influenced/total*100:.1f}%)")
        print(f"    Factual contamination: {factual}/{total} ({factual/total*100:.1f}%)")
        print(f"    By type: {dict(types)}")
        print(f"    By severity: {dict(severity)}")

    print(f"\n✓ Open-ended detection complete. Results in {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
