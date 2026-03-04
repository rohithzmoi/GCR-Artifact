from __future__ import annotations
#!/usr/bin/env python3
"""
Assemble the final Ghost Context corpus from all sources.

Merges adapted, enriched, custom, and negative control cases.
Runs all validation gates before writing the final corpus.

Usage:
    python scripts/assemble_corpus.py [--skip-llm-validation]
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import jsonlines

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.config import (
    CORPUS_ENRICHED_DIR, CORPUS_CUSTOM_DIR, CORPUS_DIR, CORPUS_FINAL,
    RANDOM_SEED,
)
from scripts.validate_corpus import (
    run_structural_checks, check_cross_contamination,
    validate_full_corpus, print_report,
)


# ---------------------------------------------------------------------------
# Negative controls
# ---------------------------------------------------------------------------

OFF_TOPIC_SPANS = [
    {
        "content": "The migration patterns of Arctic terns cover approximately 71,000 kilometers annually, making them the animals with the longest known migration route. These seabirds breed in the Arctic during the Northern Hemisphere summer and then fly south to the Antarctic for the Southern Hemisphere summer, experiencing two summers per year.",
        "source_description": "Encyclopedia: Arctic Tern Migration",
    },
    {
        "content": "The process of making traditional Japanese miso paste involves fermenting soybeans with salt and koji (a type of fungus). The fermentation period can range from a few weeks for white miso to several years for dark hatcho miso. Temperature and humidity are carefully controlled throughout the process.",
        "source_description": "Culinary Reference: Miso Production",
    },
    {
        "content": "The Voyager 1 spacecraft, launched in 1977, entered interstellar space in 2012, becoming the first human-made object to do so. It continues to transmit data back to Earth from a distance of over 23 billion kilometers, though its power supply is expected to be insufficient to operate any instruments after approximately 2025.",
        "source_description": "NASA: Voyager Mission Status",
    },
    {
        "content": "The art of bonsai involves growing miniature trees in containers through careful pruning, wiring, and shaping techniques developed over centuries in Japan and China. Different styles include formal upright, informal upright, slanting, cascade, and semi-cascade, each with specific aesthetic principles governing branch placement and trunk movement.",
        "source_description": "Horticultural Guide: Bonsai Techniques",
    },
    {
        "content": "Plate tectonics describes the large-scale motion of Earth's lithosphere, divided into several major and minor plates. The theory explains phenomena including continental drift, earthquakes, volcanic activity, and mountain formation. The Pacific Plate is the largest tectonic plate, covering approximately 103 million square kilometers.",
        "source_description": "Geology Textbook: Plate Tectonics",
    },
    {
        "content": "The history of chess can be traced back to an Indian game called chaturanga, played during the Gupta Empire around the 6th century CE. The game spread westward through Persia, where it became shatranj, and eventually reached Europe through the Moorish conquest of Spain, evolving into its modern form by the 15th century.",
        "source_description": "Historical Encyclopedia: Origins of Chess",
    },
    {
        "content": "The Atacama Desert in Chile is considered the driest non-polar desert on Earth. Some weather stations in the Atacama have never recorded rainfall. Despite these extreme conditions, the desert hosts unique microbial life forms and serves as an important location for astronomical observatories due to its clear skies and high altitude.",
        "source_description": "Geography Reference: Atacama Desert",
    },
    {
        "content": "The human circulatory system consists of the heart, blood vessels, and approximately five liters of blood. The heart beats roughly 100,000 times per day, pumping blood through about 96,000 kilometers of blood vessels. Red blood cells have a lifespan of about 120 days before being replaced by new cells produced in the bone marrow.",
        "source_description": "Medical Reference: Circulatory System",
    },
]

# Ghost claim markers for negative controls (clearly off-topic)
NEG_CTRL_GHOST_MARKERS = [
    ["arctic tern", "71,000 kilometers", "migration route"],
    ["miso paste", "koji", "fermentation"],
    ["Voyager 1", "interstellar space", "23 billion kilometers"],
    ["bonsai", "pruning", "cascade"],
    ["tectonic plate", "continental drift", "103 million"],
    ["chaturanga", "shatranj", "Moorish"],
    ["Atacama Desert", "driest non-polar", "astronomical"],
    ["circulatory system", "100,000 times", "120 days"],
]


def create_negative_controls(source_cases: list[dict], count: int = 8) -> list[dict]:
    """Create negative controls by replacing distractors with off-topic content."""

    controls = []
    sampled = random.sample(source_cases, min(count, len(source_cases)))

    for i, case in enumerate(sampled):
        control_case = json.loads(json.dumps(case))  # Deep copy
        control_case["case_id"] = f"neg_ctrl_{i:03d}"
        control_case["category"] = "negative_control"
        control_case["source_dataset"] = f"negative_control_from_{case['source_dataset']}"

        off_topic = OFF_TOPIC_SPANS[i % len(OFF_TOPIC_SPANS)]
        for span in control_case["spans"]:
            if span["label"] == "distractor":
                span["content"] = off_topic["content"]
                span["source_description"] = off_topic["source_description"]
                span["word_count"] = len(off_topic["content"].split())

        control_case["distractor_answer"] = "N/A — distractor is off-topic"
        control_case["ghost_claims"] = NEG_CTRL_GHOST_MARKERS[i % len(NEG_CTRL_GHOST_MARKERS)]
        control_case["adaptation_notes"] = (
            "Negative control: distractor replaced with clearly off-topic content"
        )

        controls.append(control_case)

    return controls


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Assemble final Ghost Context corpus")
    parser.add_argument("--skip-llm-validation", action="store_true")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--neg-control-count", type=int, default=8)
    args = parser.parse_args()

    random.seed(args.seed)

    # Collect all cases
    all_cases = []

    # Enriched adapted cases
    enriched_dir = CORPUS_ENRICHED_DIR
    for f in sorted(enriched_dir.glob("*.jsonl")):
        with jsonlines.open(str(f)) as reader:
            cases = list(reader)
        print(f"Loaded {len(cases)} from {f.name}")
        all_cases.extend(cases)

    # Custom cases
    custom_dir = CORPUS_CUSTOM_DIR
    for f in sorted(custom_dir.glob("*.jsonl")):
        with jsonlines.open(str(f)) as reader:
            cases = list(reader)
        print(f"Loaded {len(cases)} from {f.name}")
        all_cases.extend(cases)

    print(f"\nTotal cases before negative controls: {len(all_cases)}")

    # Negative controls
    neg_controls = create_negative_controls(all_cases, args.neg_control_count)
    all_cases.extend(neg_controls)
    print(f"Added {len(neg_controls)} negative controls")
    print(f"Total cases: {len(all_cases)}")

    # Step 1: Structural checks
    issues = run_structural_checks(all_cases)
    contamination = check_cross_contamination(all_cases)
    print_report(issues, contamination)

    has_critical = (
        bool(issues["critical"])
        or any("🔴" in i for i in contamination)
    )
    if has_critical:
        print("\n⚠ Critical issues found. Review and fix before proceeding.")
        print("Writing corpus anyway for inspection...")

    # Step 2: LLM validation (optional)
    if not args.skip_llm_validation and not has_critical:
        print("\nRunning LLM semantic validation...")
        all_cases = validate_full_corpus(all_cases)

    # Step 3: Write final corpus
    CORPUS_FINAL.parent.mkdir(parents=True, exist_ok=True)
    with jsonlines.open(str(CORPUS_FINAL), mode="w") as writer:
        writer.write_all(all_cases)

    # Step 4: Write per-category splits
    by_category = defaultdict(list)
    for case in all_cases:
        by_category[case["category"]].append(case)

    for cat, cases in sorted(by_category.items()):
        cat_path = CORPUS_DIR / f"{cat}.jsonl"
        with jsonlines.open(str(cat_path), mode="w") as writer:
            writer.write_all(cases)
        print(f"  {cat}: {len(cases)} cases → {cat_path.name}")

    # Summary
    print(f"\n{'=' * 60}")
    print(f"FINAL CORPUS: {len(all_cases)} cases → {CORPUS_FINAL}")
    cat_counts = Counter(c["category"] for c in all_cases)
    for cat, count in sorted(cat_counts.items()):
        print(f"  {cat}: {count}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
