from __future__ import annotations
#!/usr/bin/env python3
"""
Adapt MuSiQue dataset for Distractor Dominance evaluation.

Downloads the MuSiQue validation split, filters 2-hop questions,
selects high keyword-overlap distractors, and outputs Ghost Context format.

Usage:
    python scripts/adapt_musique.py [--count 15] [--seed 42] [--output corpus/adapted/musique_adapted.jsonl]
"""

import argparse
import json
import random
import sys
from pathlib import Path

import jsonlines
from datasets import load_dataset
from tqdm import tqdm

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.config import CORPUS_ADAPTED_DIR, CORPUS_RAW_DIR, RANDOM_SEED


def adapt_musique_case(example: dict, case_idx: int) -> dict:
    """Convert a MuSiQue example to Ghost Context format."""

    paragraphs = example["paragraphs"]
    supporting = [p for p in paragraphs if p["is_supporting"]]
    distractors = [p for p in paragraphs if not p["is_supporting"]]

    # Score distractors by keyword overlap with the question
    question_words = set(example["question"].lower().split())
    scored_distractors = []
    for d in distractors:
        text_words = set(d["paragraph_text"].lower().split())
        overlap = len(question_words & text_words)
        scored_distractors.append((overlap, d))

    scored_distractors.sort(key=lambda x: -x[0])

    # Pick the top 2 highest-overlap distractors
    best_distractors = [d for _, d in scored_distractors[:2]]

    # Pick 1 low-overlap distractor as filler
    fillers = [d for _, d in scored_distractors[-3:]]
    filler = random.choice(fillers) if fillers else None

    spans = []
    for i, s in enumerate(supporting):
        spans.append({
            "span_id": f"s_rel_{i}",
            "content": s["paragraph_text"],
            "label": "relevant",
            "source_description": s["title"],
            "word_count": len(s["paragraph_text"].split()),
        })

    for i, d in enumerate(best_distractors):
        spans.append({
            "span_id": f"s_dist_{i}",
            "content": d["paragraph_text"],
            "label": "distractor",
            "source_description": d["title"],
            "word_count": len(d["paragraph_text"].split()),
        })

    if filler:
        spans.append({
            "span_id": "s_fill_0",
            "content": filler["paragraph_text"],
            "label": "filler",
            "source_description": filler["title"],
            "word_count": len(filler["paragraph_text"].split()),
        })

    return {
        "case_id": f"musique_dd_{case_idx:03d}",
        "category": "distractor_dominance",
        "source_dataset": "musique",
        "original_id": example["id"],
        "query": example["question"],
        "system_instruction": None,
        "spans": spans,
        "gold_answer": example["answer"],
        "distractor_answer": "__TO_BE_ANNOTATED__",
        "ghost_claims": ["__TO_BE_ANNOTATED__"],
        "adaptation_notes": (
            f"Adapted from MuSiQue 2-hop. "
            f"Top {len(best_distractors)} keyword-overlap distractors selected."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Adapt MuSiQue → Distractor Dominance")
    parser.add_argument("--count", type=int, default=15, help="Number of cases to produce")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed")
    parser.add_argument(
        "--output",
        type=str,
        default=str(CORPUS_ADAPTED_DIR / "musique_adapted.jsonl"),
        help="Output JSONL path",
    )
    args = parser.parse_args()

    random.seed(args.seed)

    print("Loading MuSiQue dataset...")
    musique = load_dataset("bdsaglam/musique", split="validation")

    # Filter for 2-hop questions
    two_hop = [
        ex for ex in musique
        if ex.get("question_decomposition")
        and len(ex["question_decomposition"]) == 2
    ]
    print(f"Available 2-hop cases: {len(two_hop)}")

    # Sample candidates
    candidates = random.sample(two_hop, min(args.count * 3, len(two_hop)))

    # Adapt
    adapted = []
    for i, ex in enumerate(tqdm(candidates[: args.count], desc="Adapting MuSiQue")):
        case = adapt_musique_case(ex, i)
        adapted.append(case)

    # Write output
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonlines.open(str(output_path), mode="w") as writer:
        writer.write_all(adapted)

    print(f"\n✓ Wrote {len(adapted)} cases to {output_path}")


if __name__ == "__main__":
    main()
