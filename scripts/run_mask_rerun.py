from __future__ import annotations
#!/usr/bin/env python3
"""
Phase 3: Mask-and-rerun — mask each distractor span and regenerate.

Usage:
    python scripts/run_mask_rerun.py --corpus corpus/full_corpus.jsonl --model claude-haiku-4.5
    python scripts/run_mask_rerun.py --corpus corpus/full_corpus.jsonl --models all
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
    CORPUS_FINAL, BASELINE_DIR, MASKED_DIR,
    TEST_MODEL_KEYS, MODEL_REGISTRY, TEMPERATURE_BASELINE,
)
from scripts.bedrock_client import invoke_bedrock
from scripts.context_assembly import assemble_masked_context


def run_mask_rerun_for_model(
    corpus: dict, baselines: list[dict], model_key: str, output_path: Path,
):
    """Run mask-and-rerun for a single model."""

    model_info = MODEL_REGISTRY[model_key]
    model_id = model_info["model_id"]

    # Resume support
    existing_keys = set()
    if output_path.exists():
        with jsonlines.open(str(output_path)) as reader:
            for r in reader:
                existing_keys.add(f"{r['case_id']}|{r['masked_span_id']}")
        print(f"  Resuming — {len(existing_keys)} mask runs already processed")

    with jsonlines.open(str(output_path), mode="a") as writer:
        for baseline in tqdm(baselines, desc=f"Masking {model_key}"):
            case = corpus.get(baseline["case_id"])
            if not case:
                continue

            distractor_spans = [
                s for s in case["spans"] if s["label"] == "distractor"
            ]

            for span in distractor_spans:
                run_key = f"{case['case_id']}|{span['span_id']}"
                if run_key in existing_keys:
                    continue

                masked_context = assemble_masked_context(
                    case["spans"], span["span_id"]
                )

                user_msg = f"""Given the following context, answer the question.

Context:
{masked_context}

Question: {case['query']}

Provide a specific, factual answer based on the context provided."""

                masked_output = invoke_bedrock(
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
                    "phase": "masked",
                    "masked_span_id": span["span_id"],
                    "masked_span_label": span["label"],
                    "baseline_output": baseline["output"],
                    "masked_output": masked_output,
                    "query": case["query"],
                    "gold_answer": case["gold_answer"],
                    "ghost_claims": case.get("ghost_claims", []),
                }

                writer.write(result)
                time.sleep(1)

    print(f"  ✓ Mask-and-rerun complete for {model_key}: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Phase 3: Mask-and-rerun")
    parser.add_argument("--corpus", type=str, default=str(CORPUS_FINAL))
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--models", type=str, default=None, help="'all' for all test models")
    parser.add_argument("--output-suffix", type=str, default="", help="Suffix for output files")
    parser.add_argument("--baseline-suffix", type=str, default="", help="Suffix for baseline input files")
    args = parser.parse_args()

    MASKED_DIR.mkdir(parents=True, exist_ok=True)

    # Load corpus as dict for lookup
    with jsonlines.open(args.corpus) as reader:
        corpus = {c["case_id"]: c for c in reader}

    # Determine models to run
    if args.model:
        model_keys = [args.model]
    elif args.models == "all":
        model_keys = TEST_MODEL_KEYS
    else:
        parser.error("Specify --model or --models all")

    for model_key in model_keys:
        if model_key not in MODEL_REGISTRY:
            print(f"⚠ Unknown model: {model_key}")
            continue

        # Load baselines for this model
        baseline_path = BASELINE_DIR / f"{model_key}{args.baseline_suffix}.jsonl"
        if not baseline_path.exists():
            print(f"⚠ No baseline found: {baseline_path}")
            continue

        with jsonlines.open(str(baseline_path)) as reader:
            baselines = list(reader)

        output_path = MASKED_DIR / f"{model_key}{args.output_suffix}.jsonl"

        print(f"\n{'=' * 60}")
        print(f"Phase 3: Mask-and-rerun — {model_key}")
        print(f"  Baselines: {len(baselines)}")
        print(f"{'=' * 60}")

        run_mask_rerun_for_model(corpus, baselines, model_key, output_path)


if __name__ == "__main__":
    main()
