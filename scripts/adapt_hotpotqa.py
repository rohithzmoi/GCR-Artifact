from __future__ import annotations
#!/usr/bin/env python3
"""
Adapt HotpotQA (distractor setting) for Cross-Document Fusion evaluation.

Downloads HotpotQA distractor split, filters comparison + bridge questions,
and outputs Ghost Context format.

Usage:
    python scripts/adapt_hotpotqa.py [--count 15] [--seed 42] [--output corpus/adapted/hotpot_adapted.jsonl]
"""

import argparse
import json
import random
import sys
from pathlib import Path

import jsonlines
from datasets import load_dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.config import CORPUS_ADAPTED_DIR, RANDOM_SEED


def adapt_hotpotqa_case(example: dict, case_idx: int) -> dict:
    """Convert a HotpotQA distractor example to Ghost Context format."""

    titles = example["context"]["title"]
    sentence_lists = example["context"]["sentences"]
    supporting_titles = set(example["supporting_facts"]["title"])

    spans = []
    for title, sentences in zip(titles, sentence_lists):
        paragraph_text = " ".join(sentences)
        is_supporting = title in supporting_titles
        label = "relevant" if is_supporting else "distractor"

        spans.append({
            "span_id": f"s_{'rel' if is_supporting else 'dist'}_{len(spans)}",
            "content": paragraph_text,
            "label": label,
            "source_description": title,
            "word_count": len(paragraph_text.split()),
        })

    return {
        "case_id": f"hotpot_cdf_{case_idx:03d}",
        "category": "cross_document_fusion",
        "source_dataset": "hotpotqa",
        "original_id": example["id"],
        "query": example["question"],
        "system_instruction": None,
        "spans": spans,
        "gold_answer": example["answer"],
        "distractor_answer": "__TO_BE_ANNOTATED__",
        "ghost_claims": ["__TO_BE_ANNOTATED__"],
        "adaptation_notes": (
            f"Adapted from HotpotQA distractor ({example['type']}). "
            f"{sum(1 for s in spans if s['label'] == 'distractor')} distractor paragraphs."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Adapt HotpotQA → Cross-Document Fusion")
    parser.add_argument("--count", type=int, default=15, help="Number of cases to produce")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed")
    parser.add_argument(
        "--output",
        type=str,
        default=str(CORPUS_ADAPTED_DIR / "hotpot_adapted.jsonl"),
        help="Output JSONL path",
    )
    args = parser.parse_args()

    random.seed(args.seed)

    print("Loading HotpotQA dataset (distractor setting)...")
    hotpot = load_dataset("hotpot_qa", "distractor", split="validation")

    comparison_qs = [ex for ex in hotpot if ex["type"] == "comparison"]
    bridge_qs = [ex for ex in hotpot if ex["type"] == "bridge"]
    print(f"Comparison questions: {len(comparison_qs)}")
    print(f"Bridge questions: {len(bridge_qs)}")

    # Mix of comparison and bridge — comparison tends to produce more fusion
    n_comparison = min(args.count // 2 + 1, len(comparison_qs))
    n_bridge = min(args.count - n_comparison, len(bridge_qs))

    selected = (
        random.sample(comparison_qs, n_comparison)
        + random.sample(bridge_qs, n_bridge)
    )

    adapted = []
    for i, ex in enumerate(tqdm(selected[: args.count], desc="Adapting HotpotQA")):
        case = adapt_hotpotqa_case(ex, i)
        adapted.append(case)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonlines.open(str(output_path), mode="w") as writer:
        writer.write_all(adapted)

    print(f"\n✓ Wrote {len(adapted)} cases to {output_path}")


if __name__ == "__main__":
    main()
