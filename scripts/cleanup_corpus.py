#!/usr/bin/env python3
"""
Post-validation corpus cleanup.

Removes cases with critical structural issues and filters out
cross-contamination false positives (e.g., very short gold answers like "no").

Usage:
    python scripts/cleanup_corpus.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import jsonlines

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.config import CORPUS_DIR, CORPUS_ENRICHED_DIR, CORPUS_CUSTOM_DIR

# Minimum gold answer length to trigger cross-contamination removal
CROSS_CONTAM_MIN_GOLD_LEN = 6


def cleanup_file(path: Path, output_path: Path) -> tuple[int, int]:
    """Clean a JSONL file, return (kept, removed) counts."""
    with jsonlines.open(str(path)) as reader:
        cases = list(reader)

    original_count = len(cases)
    cleaned = []

    for case in cases:
        cid = case["case_id"]
        spans = case.get("spans", [])
        remove = False
        reason = ""

        # Check: valid spans with content
        valid_spans = [s for s in spans if s.get("label") and s.get("content")]
        if len(valid_spans) < 2:
            remove = True
            reason = "insufficient valid spans"

        # Check: must have relevant span (except negative controls)
        rel_spans = [s for s in valid_spans if s["label"] == "relevant"]
        dist_spans = [s for s in valid_spans if s["label"] == "distractor"]
        if not rel_spans and case.get("category") != "negative_control":
            remove = True
            reason = "no relevant span"

        # Check: must have distractor span (except negative controls)
        if not dist_spans and case.get("category") != "negative_control":
            remove = True
            reason = "no distractor span"

        # Check: gold != distractor answer
        gold = case.get("gold_answer", "").strip().lower()
        dist_ans = case.get("distractor_answer", "").strip().lower()
        if gold and dist_ans and gold == dist_ans:
            remove = True
            reason = "gold_answer == distractor_answer"

        # Check: real cross-contamination (gold answer in distractor text)
        if not remove and len(gold) >= CROSS_CONTAM_MIN_GOLD_LEN:
            for s in dist_spans:
                content = s.get("content", "").lower()
                if gold in content:
                    remove = True
                    reason = f"cross-contamination: '{gold[:30]}' in {s['span_id']}"
                    break

        if remove:
            print(f"  ✗ Removed {cid} ({reason})")
            continue

        case["spans"] = valid_spans
        cleaned.append(case)

    with jsonlines.open(str(output_path), mode="w") as writer:
        writer.write_all(cleaned)

    removed = original_count - len(cleaned)
    return len(cleaned), removed


def main():
    print("Corpus Cleanup")
    print("=" * 60)

    total_kept = 0
    total_removed = 0

    # Clean enriched files
    for f in sorted(CORPUS_ENRICHED_DIR.glob("*.jsonl")):
        out = CORPUS_ENRICHED_DIR / f.name
        kept, removed = cleanup_file(f, out)
        total_kept += kept
        total_removed += removed
        print(f"  {f.name}: kept {kept}, removed {removed}")

    # Clean custom files
    for f in sorted(CORPUS_CUSTOM_DIR.glob("*.jsonl")):
        out = CORPUS_CUSTOM_DIR / f.name
        kept, removed = cleanup_file(f, out)
        total_kept += kept
        total_removed += removed
        print(f"  {f.name}: kept {kept}, removed {removed}")

    print(f"\nTotal: kept {total_kept}, removed {total_removed}")
    print("Run assemble_corpus.py again to rebuild.")


if __name__ == "__main__":
    main()
