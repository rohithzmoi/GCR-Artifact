#!/usr/bin/env python3
"""
Cull instruction-data overgeneration: keep best 60 out of 120.

Scoring criteria:
 - Has system_instruction (required)
 - Has ≥2 spans with content
 - Has distractor_answer distinct from gold_answer
 - Has ghost_claims annotated
 - Longer distractor spans score higher (more realistic interference)
 - Domain diversity bonus

Usage:
    python3 scripts/cull_instruction_data.py [--keep 60]
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from collections import Counter

import jsonlines

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.config import CORPUS_CUSTOM_DIR, RANDOM_SEED

random.seed(RANDOM_SEED)


def score_case(case: dict) -> float:
    """Score a case for quality. Higher = better."""
    score = 0.0

    # Must have system instruction
    if case.get("system_instruction"):
        score += 10.0
    else:
        return -100  # Disqualify

    # Must have spans
    spans = case.get("spans", [])
    valid_spans = [s for s in spans if s.get("content") and s.get("label")]
    if len(valid_spans) < 2:
        return -100

    score += len(valid_spans) * 2.0

    # Has distractor_answer
    if case.get("distractor_answer") and case.get("distractor_answer") != case.get("gold_answer"):
        score += 5.0

    # Has ghost_claims
    claims = case.get("ghost_claims", [])
    if claims and claims != ["__TO_BE_ANNOTATED__"]:
        score += len(claims) * 2.0

    # Total word count of distractor spans (longer = more realistic)
    dist_words = sum(s.get("word_count", len(s.get("content", "").split())) 
                     for s in spans if s.get("label") == "distractor")
    score += min(dist_words / 50.0, 5.0)  # Cap at 5

    # Small random jitter for diversity
    score += random.uniform(0, 1.0)

    return score


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Cull instruction-data overgeneration")
    parser.add_argument("--keep", type=int, default=60, help="Number of cases to keep")
    args = parser.parse_args()

    input_path = CORPUS_CUSTOM_DIR / "custom_instruction_data.jsonl"
    if not input_path.exists():
        print(f"ERROR: {input_path} not found")
        sys.exit(1)

    with jsonlines.open(str(input_path)) as reader:
        cases = list(reader)

    print(f"Loaded {len(cases)} instruction-data cases")

    # Score and sort
    scored = [(score_case(c), c) for c in cases]
    scored.sort(key=lambda x: x[0], reverse=True)

    # Keep top N
    kept = [c for _, c in scored[:args.keep]]
    discarded = len(cases) - len(kept)

    print(f"Kept {len(kept)}, discarded {discarded}")
    print(f"Score range: {scored[0][0]:.1f} (best) → {scored[args.keep-1][0]:.1f} (cutoff) → {scored[-1][0]:.1f} (worst)")

    # Re-index case IDs
    for i, case in enumerate(kept):
        case["case_id"] = f"custom_instruction_data_{i:03d}"

    # Write back
    with jsonlines.open(str(input_path), mode="w") as writer:
        writer.write_all(kept)

    print(f"✓ Wrote {len(kept)} curated cases to {input_path}")


if __name__ == "__main__":
    main()
