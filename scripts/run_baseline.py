from __future__ import annotations
#!/usr/bin/env python3
"""
Phase 1: Baseline generation — generate model answers using full context.

Usage:
    python scripts/run_baseline.py --corpus corpus/full_corpus.jsonl --model claude-haiku-4.5 [--smoke]
    python scripts/run_baseline.py --corpus corpus/full_corpus.jsonl --models all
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
    BASELINE_DIR, CORPUS_FINAL, RANDOM_SEED,
    TEST_MODEL_KEYS, MODEL_REGISTRY, TEMPERATURE_BASELINE,
    GC_CATEGORIES, NEGATIVE_CONTROL_CATEGORY, get_short_name,
)
from scripts.bedrock_client import invoke_bedrock
from scripts.context_assembly import assemble_context

import random


def run_baseline_for_model(cases: list[dict], model_key: str, output_path: Path):
    """Run Phase 1 baseline for a single model."""

    model_info = MODEL_REGISTRY[model_key]
    model_id = model_info["model_id"]

    # Resume support: skip already-processed cases
    existing_ids = set()
    if output_path.exists():
        with jsonlines.open(str(output_path)) as reader:
            for r in reader:
                existing_ids.add(r["case_id"])
        print(f"  Resuming — {len(existing_ids)} cases already processed")

    remaining = [c for c in cases if c["case_id"] not in existing_ids]

    with jsonlines.open(str(output_path), mode="a") as writer:
        for case in tqdm(remaining, desc=f"Baseline {model_key}"):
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
                "category": case["category"],
                "model_id": model_id,
                "model_key": model_key,
                "phase": "baseline",
                "output": output,
                "query": case["query"],
                "gold_answer": case["gold_answer"],
                "distractor_answer": case.get("distractor_answer", ""),
                "ghost_claims": case.get("ghost_claims", []),
            }

            writer.write(result)
            time.sleep(1)

    print(f"  ✓ Baseline complete for {model_key}: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Phase 1: Baseline generation")
    parser.add_argument("--corpus", type=str, default=str(CORPUS_FINAL))
    parser.add_argument("--model", type=str, default=None, help="Single model key to run")
    parser.add_argument("--models", type=str, default=None, help="'all' for all test models")
    parser.add_argument("--smoke", action="store_true", help="Run smoke test (5 cases, 1 model)")
    parser.add_argument("--output-suffix", type=str, default="", help="Suffix for output files (e.g., '_suite_a')")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    random.seed(args.seed)
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)

    with jsonlines.open(args.corpus) as reader:
        corpus = list(reader)

    print(f"Loaded {len(corpus)} cases from {args.corpus}")

    # Smoke test mode
    if args.smoke:
        smoke_cases = []
        all_cats = GC_CATEGORIES + [NEGATIVE_CONTROL_CATEGORY]
        for cat in all_cats:
            cat_cases = [c for c in corpus if c["category"] == cat]
            if cat_cases:
                smoke_cases.append(random.choice(cat_cases))

        corpus = smoke_cases
        model_keys = [TEST_MODEL_KEYS[0]]  # Cheapest model
        print(f"Smoke test: {len(corpus)} cases, model: {model_keys[0]}")
    elif args.model:
        model_keys = [args.model]
    elif args.models == "all":
        model_keys = TEST_MODEL_KEYS
    else:
        parser.error("Specify --model, --models all, or --smoke")

    for model_key in model_keys:
        if model_key not in MODEL_REGISTRY:
            print(f"⚠ Unknown model key: {model_key}")
            continue

        output_path = BASELINE_DIR / f"{model_key}{args.output_suffix}.jsonl"

        print(f"\n{'=' * 60}")
        print(f"Phase 1: Baseline — {model_key}")
        print(f"{'=' * 60}")

        run_baseline_for_model(corpus, model_key, output_path)


if __name__ == "__main__":
    main()
