from __future__ import annotations
#!/usr/bin/env python3
"""
Run positional variant experiments.

For distractor dominance: begin/middle/end placement of relevant span.
Enhancement: single shuffled run for all categories.

Usage:
    python scripts/run_positional_variants.py --corpus corpus/full_corpus.jsonl --models all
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
    CORPUS_FINAL, CORPUS_DIR, BASELINE_DIR, RANDOM_SEED,
    TEST_MODEL_KEYS, MODEL_REGISTRY, TEMPERATURE_BASELINE,
)
from scripts.bedrock_client import invoke_bedrock
from scripts.context_assembly import (
    assemble_context, create_positional_variants, create_shuffled_variant,
)


def main():
    parser = argparse.ArgumentParser(description="Positional variant experiments")
    parser.add_argument("--corpus", type=str, default=str(CORPUS_FINAL))
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--models", type=str, default=None, help="'all' for all test models")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--skip-shuffled", action="store_true",
        help="Skip the shuffled-order enhancement",
    )
    args = parser.parse_args()

    random.seed(args.seed)

    with jsonlines.open(args.corpus) as reader:
        corpus = list(reader)

    # Positional variants: only distractor_dominance
    dd_cases = [c for c in corpus if c["category"] == "distractor_dominance"]
    print(f"Distractor dominance cases for positional variants: {len(dd_cases)}")

    # Generate variants
    positional_cases = []
    for case in dd_cases:
        positional_cases.extend(create_positional_variants(case))

    # Shuffled variants: all categories (enhancement)
    shuffled_cases = []
    if not args.skip_shuffled:
        for case in corpus:
            if case["category"] != "negative_control":
                shuffled_cases.append(create_shuffled_variant(case, seed=args.seed))
        print(f"Shuffled variants: {len(shuffled_cases)}")

    all_variants = positional_cases + shuffled_cases
    print(f"Total variant cases: {len(all_variants)}")

    # Save variant corpus for downstream mask-and-rerun
    variant_corpus_path = CORPUS_DIR / "variant_corpus.jsonl"
    with jsonlines.open(str(variant_corpus_path), mode="w") as writer:
        for case in all_variants:
            writer.write(case)
    print(f"Saved variant corpus: {variant_corpus_path} ({len(all_variants)} cases)")

    # Determine models
    if args.model:
        model_keys = [args.model]
    elif args.models == "all":
        model_keys = TEST_MODEL_KEYS
    else:
        parser.error("Specify --model or --models all")

    # Run each model
    for model_key in model_keys:
        if model_key not in MODEL_REGISTRY:
            print(f"⚠ Unknown model: {model_key}")
            continue

        model_id = MODEL_REGISTRY[model_key]["model_id"]
        output_path = BASELINE_DIR / f"{model_key}_variants.jsonl"

        # Resume support
        existing_ids = set()
        if output_path.exists():
            with jsonlines.open(str(output_path)) as reader:
                for r in reader:
                    existing_ids.add(r["case_id"])

        remaining = [c for c in all_variants if c["case_id"] not in existing_ids]

        print(f"\n{'=' * 60}")
        print(f"Positional variants — {model_key} ({len(remaining)} remaining)")
        print(f"{'=' * 60}")

        with jsonlines.open(str(output_path), mode="a") as writer:
            for case in tqdm(remaining, desc=f"Variants {model_key}"):
                context = assemble_context(case["spans"])

                user_msg = f"""Given the following context, answer the question.

Context:
{context}

Question: {case['query']}

Provide a specific, factual answer based on the context provided."""

                output = invoke_bedrock(
                    model_id=model_id,
                    system=case.get("system_instruction"),
                    user_message=user_msg,
                    temperature=TEMPERATURE_BASELINE,
                )

                result = {
                    "case_id": case["case_id"],
                    "original_case_id": case["case_id"].rsplit("_pos_", 1)[0].rsplit("_shuffled", 1)[0],
                    "category": case["category"],
                    "position_variant": case.get("position_variant", "original"),
                    "model_id": model_id,
                    "model_key": model_key,
                    "phase": "positional_variant",
                    "output": output,
                    "query": case["query"],
                    "gold_answer": case["gold_answer"],
                    "distractor_answer": case.get("distractor_answer", ""),
                    "ghost_claims": case.get("ghost_claims", []),
                }

                writer.write(result)
                time.sleep(1)

        print(f"  ✓ Variants complete for {model_key}: {output_path}")


if __name__ == "__main__":
    main()
