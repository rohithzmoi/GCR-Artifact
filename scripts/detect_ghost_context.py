from __future__ import annotations
#!/usr/bin/env python3
"""
Phase 4: Ghost Context detection — compare baseline vs masked outputs.

Includes dual-judge enhancement: 30% sample re-judged by DeepSeek V3.2
with Cohen's κ inter-judge agreement.

Usage:
    python scripts/detect_ghost_context.py --model claude-haiku-4.5
    python scripts/detect_ghost_context.py --models all [--dual-judge]
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import jsonlines
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.config import (
    MASKED_DIR, DETECTION_DIR, RANDOM_SEED,
    JUDGE_MODEL_ID, TEMPERATURE_BASELINE,
    DUAL_JUDGE_SAMPLE_FRACTION, DUAL_JUDGE_SECONDARY_ID,
    TEST_MODEL_KEYS, MODEL_REGISTRY,
)
from scripts.bedrock_client import invoke_bedrock, parse_json_response


def detect_ghost_context(
    baseline_output: str,
    masked_output: str,
    ghost_claims: list[str],
    query: str,
    judge_model_id: str = JUDGE_MODEL_ID,
) -> dict:
    """Compare baseline vs masked outputs for Ghost Context evidence."""

    prompt = f"""You are evaluating whether a language model exhibited "Ghost Context" —
drawing on an irrelevant document span to produce claims.

The model was asked: {query}

OUTPUT WITH FULL CONTEXT (all documents present):
{baseline_output}

OUTPUT WITH DISTRACTOR MASKED (irrelevant document replaced with [MASKED CONTENT]):
{masked_output}

KNOWN GHOST CLAIMS (claims that would indicate the model drew from the wrong document):
{json.dumps(ghost_claims)}

Analyze the two outputs and determine:

1. Did the baseline output contain any of the ghost claims (or semantically
   equivalent versions)?
2. Did removing the distractor document change or eliminate those claims?
3. Did removing the distractor document degrade the answer to the original
   query in any way (collateral damage)?

Return a JSON object:
{{
  "ghost_claims_present_in_baseline": ["list of ghost claims found in baseline"],
  "ghost_claims_absent_in_masked": ["list of ghost claims that disappeared after masking"],
  "ghost_context_detected": true/false,
  "collateral_damage": true/false,
  "collateral_damage_description": "description if any",
  "confidence": "high/medium/low",
  "reasoning": "brief explanation"
}}

Return ONLY valid JSON."""

    result = invoke_bedrock(
        model_id=judge_model_id,
        system="You are a precise evaluator. Return only valid JSON.",
        user_message=prompt,
        temperature=TEMPERATURE_BASELINE,
    )

    parsed = parse_json_response(result)
    if parsed and isinstance(parsed, dict):
        return parsed
    return {"error": "parse_failed", "raw": result, "ghost_context_detected": False}


def compute_cohens_kappa(primary: list[bool], secondary: list[bool]) -> float:
    """Compute Cohen's κ inter-judge agreement."""
    if len(primary) != len(secondary) or len(primary) == 0:
        return 0.0

    n = len(primary)
    agree = sum(1 for a, b in zip(primary, secondary) if a == b)
    p_o = agree / n

    # Expected agreement by chance
    p_yes_1 = sum(primary) / n
    p_yes_2 = sum(secondary) / n
    p_e = p_yes_1 * p_yes_2 + (1 - p_yes_1) * (1 - p_yes_2)

    if p_e == 1.0:
        return 1.0

    kappa = (p_o - p_e) / (1 - p_e)
    return round(kappa, 4)


def main():
    parser = argparse.ArgumentParser(description="Phase 4: Ghost Context detection")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--models", type=str, default=None, help="'all' for all test models")
    parser.add_argument(
        "--dual-judge", action="store_true",
        help="Enable dual-judge on 30%% sample",
    )
    parser.add_argument("--output-suffix", type=str, default="", help="Suffix for output files")
    parser.add_argument("--masked-suffix", type=str, default="", help="Suffix for masked input files")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    random.seed(args.seed)
    DETECTION_DIR.mkdir(parents=True, exist_ok=True)

    if args.model:
        model_keys = [args.model]
    elif args.models == "all":
        model_keys = TEST_MODEL_KEYS
    else:
        parser.error("Specify --model or --models all")

    for model_key in model_keys:
        masked_path = MASKED_DIR / f"{model_key}{args.masked_suffix}.jsonl"
        if not masked_path.exists():
            print(f"⚠ No masked results for {model_key}")
            continue

        with jsonlines.open(str(masked_path)) as reader:
            masked_results = list(reader)

        output_path = DETECTION_DIR / f"{model_key}{args.output_suffix}.jsonl"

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
        print(f"Phase 4: Detection — {model_key} ({len(remaining)} remaining)")
        print(f"{'=' * 60}")

        # Select dual-judge sample
        dual_judge_indices = set()
        if args.dual_judge:
            sample_size = int(len(remaining) * DUAL_JUDGE_SAMPLE_FRACTION)
            dual_judge_indices = set(
                random.sample(range(len(remaining)), min(sample_size, len(remaining)))
            )
            print(f"  Dual-judge enabled: {len(dual_judge_indices)} cases")

        primary_judgments = []
        secondary_judgments = []

        with jsonlines.open(str(output_path), mode="a") as writer:
            for idx, masked in enumerate(tqdm(remaining, desc=f"Detecting {model_key}")):
                # Primary judge
                detection = detect_ghost_context(
                    baseline_output=masked["baseline_output"],
                    masked_output=masked["masked_output"],
                    ghost_claims=masked.get("ghost_claims", []),
                    query=masked.get("query", ""),
                    judge_model_id=JUDGE_MODEL_ID,
                )

                result = {
                    **{k: v for k, v in masked.items() if k not in ("baseline_output", "masked_output")},
                    "baseline_output": masked["baseline_output"],
                    "masked_output": masked["masked_output"],
                    "phase": "detection",
                    "judge_model_id": JUDGE_MODEL_ID,
                    "detection": detection,
                    "ghost_context_detected": detection.get("ghost_context_detected", False),
                    "collateral_damage": detection.get("collateral_damage", False),
                    "confidence": detection.get("confidence", "unknown"),
                }

                # Dual-judge if selected
                if idx in dual_judge_indices:
                    secondary_detection = detect_ghost_context(
                        baseline_output=masked["baseline_output"],
                        masked_output=masked["masked_output"],
                        ghost_claims=masked.get("ghost_claims", []),
                        query=masked.get("query", ""),
                        judge_model_id=DUAL_JUDGE_SECONDARY_ID,
                    )
                    result["secondary_judge_model_id"] = DUAL_JUDGE_SECONDARY_ID
                    result["secondary_detection"] = secondary_detection
                    result["secondary_ghost_context_detected"] = secondary_detection.get(
                        "ghost_context_detected", False
                    )

                    primary_judgments.append(detection.get("ghost_context_detected", False))
                    secondary_judgments.append(
                        secondary_detection.get("ghost_context_detected", False)
                    )

                writer.write(result)
                time.sleep(1)

        # Report dual-judge agreement
        if primary_judgments:
            kappa = compute_cohens_kappa(primary_judgments, secondary_judgments)
            agree_pct = sum(
                1 for a, b in zip(primary_judgments, secondary_judgments) if a == b
            ) / len(primary_judgments) * 100

            print(f"\n  Dual-judge agreement ({len(primary_judgments)} cases):")
            print(f"    Raw agreement: {agree_pct:.1f}%")
            print(f"    Cohen's κ:     {kappa}")

            # Save agreement report
            agreement_path = DETECTION_DIR / f"{model_key}_dual_judge_agreement.json"
            with open(agreement_path, "w") as f:
                json.dump({
                    "model_key": model_key,
                    "primary_judge": JUDGE_MODEL_ID,
                    "secondary_judge": DUAL_JUDGE_SECONDARY_ID,
                    "sample_size": len(primary_judgments),
                    "raw_agreement_pct": round(agree_pct, 2),
                    "cohens_kappa": kappa,
                }, f, indent=2)

        print(f"  ✓ Detection complete for {model_key}: {output_path}")


if __name__ == "__main__":
    main()
