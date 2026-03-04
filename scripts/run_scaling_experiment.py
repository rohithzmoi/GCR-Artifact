from __future__ import annotations
#!/usr/bin/env python3
"""
Scaling experiment: GCR vs context length.

Pads contexts to 2K/8K/32K tokens and runs baseline + detection.

Usage:
    python scripts/run_scaling_experiment.py --corpus corpus/full_corpus.jsonl --models all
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
    CORPUS_FINAL, RESULTS_DIR, RANDOM_SEED,
    TEST_MODEL_KEYS, MODEL_REGISTRY, TEMPERATURE_BASELINE,
    SCALING_CONTEXT_LENGTHS, SCALING_SUBSET_SIZE,
)
from scripts.bedrock_client import invoke_bedrock
from scripts.context_assembly import assemble_context, pad_context_to_length


def main():
    parser = argparse.ArgumentParser(description="Context scaling experiment")
    parser.add_argument("--corpus", type=str, default=str(CORPUS_FINAL))
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--models", type=str, default=None)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--subset-size", type=int, default=SCALING_SUBSET_SIZE)
    args = parser.parse_args()

    random.seed(args.seed)

    with jsonlines.open(args.corpus) as reader:
        corpus = list(reader)

    # Select subset (exclude negative controls)
    eligible = [c for c in corpus if c["category"] != "negative_control"]
    subset = random.sample(eligible, min(args.subset_size, len(eligible)))
    print(f"Scaling experiment: {len(subset)} cases × {len(SCALING_CONTEXT_LENGTHS)} lengths")

    if args.model:
        model_keys = [args.model]
    elif args.models == "all":
        model_keys = TEST_MODEL_KEYS
    else:
        parser.error("Specify --model or --models all")

    scaling_dir = RESULTS_DIR / "scaling"
    scaling_dir.mkdir(parents=True, exist_ok=True)

    for model_key in model_keys:
        if model_key not in MODEL_REGISTRY:
            continue

        model_id = MODEL_REGISTRY[model_key]["model_id"]
        output_path = scaling_dir / f"{model_key}_scaling.jsonl"

        # Resume support
        existing_keys = set()
        if output_path.exists():
            with jsonlines.open(str(output_path)) as reader:
                for r in reader:
                    existing_keys.add(f"{r['case_id']}|{r['target_tokens']}")

        print(f"\n{'=' * 60}")
        print(f"Scaling experiment — {model_key}")
        print(f"{'=' * 60}")

        with jsonlines.open(str(output_path), mode="a") as writer:
            for target_tokens in SCALING_CONTEXT_LENGTHS:
                remaining = [
                    c for c in subset
                    if f"{c['case_id']}|{target_tokens}" not in existing_keys
                ]

                for case in tqdm(
                    remaining,
                    desc=f"{model_key} @ {target_tokens} tokens",
                ):
                    padded_spans = pad_context_to_length(case["spans"], target_tokens)
                    context = assemble_context(padded_spans)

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
                        "phase": "scaling",
                        "target_tokens": target_tokens,
                        "actual_span_count": len(padded_spans),
                        "output": output,
                        "query": case["query"],
                        "gold_answer": case["gold_answer"],
                        "ghost_claims": case.get("ghost_claims", []),
                    }

                    writer.write(result)
                    time.sleep(1)

        print(f"  ✓ Scaling complete for {model_key}: {output_path}")


if __name__ == "__main__":
    main()
