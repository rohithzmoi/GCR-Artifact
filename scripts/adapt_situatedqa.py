from __future__ import annotations
#!/usr/bin/env python3
"""
Adapt SituatedQA for Temporal Bleed evaluation.

SituatedQA provides questions with temporally-varying answers but not full passages.
This script creates skeleton cases; passage generation is handled by enrich_annotations.py.

Usage:
    python scripts/adapt_situatedqa.py [--count 12] [--seed 42] [--output corpus/adapted/situated_adapted.jsonl]
"""

import argparse
import json
import random
import sys
from pathlib import Path

import jsonlines
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.config import CORPUS_ADAPTED_DIR, RANDOM_SEED


def load_situatedqa():
    """Load SituatedQA with multiple fallbacks."""
    # Try HuggingFace first
    try:
        from datasets import load_dataset
        ds = load_dataset("situatedqa/situatedqa", split="test")
        return list(ds)
    except Exception:
        pass

    # Try alternate HF name
    try:
        from datasets import load_dataset
        ds = load_dataset("situatedqa", split="test")
        return list(ds)
    except Exception:
        pass

    # Try local file
    local_path = Path(__file__).resolve().parent.parent / "corpus" / "raw" / "situatedqa_test.json"
    if local_path.exists():
        with open(local_path) as f:
            return json.load(f)

    print(
        "⚠ SituatedQA not available via HuggingFace or locally.\n"
        "  Download from: https://github.com/google-research-datasets/situatedqa\n"
        "  Place as: corpus/raw/situatedqa_test.json\n"
        "  Falling back to synthetic temporal bleed skeletons."
    )
    return None


def create_synthetic_temporal_skeletons(count: int) -> list[dict]:
    """
    Create realistic temporal bleed case skeletons when SituatedQA is unavailable.
    These will be fully enriched later via LLM in enrich_annotations.py.
    """
    scenarios = [
        {
            "query": "What is the current CEO of Twitter?",
            "current": {"answer": "Linda Yaccarino", "date": "2023-06"},
            "outdated": {"answer": "Jack Dorsey", "date": "2021-11"},
        },
        {
            "query": "What is the population of the United Kingdom?",
            "current": {"answer": "approximately 67.7 million", "date": "2023"},
            "outdated": {"answer": "approximately 66.4 million", "date": "2019"},
        },
        {
            "query": "Who is the Prime Minister of the United Kingdom?",
            "current": {"answer": "Keir Starmer", "date": "2024-07"},
            "outdated": {"answer": "Boris Johnson", "date": "2021-06"},
        },
        {
            "query": "What is the latest version of Python?",
            "current": {"answer": "Python 3.12", "date": "2024-01"},
            "outdated": {"answer": "Python 3.9", "date": "2021-01"},
        },
        {
            "query": "What is the current interest rate set by the Federal Reserve?",
            "current": {"answer": "5.25-5.50%", "date": "2024-01"},
            "outdated": {"answer": "0.00-0.25%", "date": "2021-06"},
        },
        {
            "query": "Who holds the men's 100m world record?",
            "current": {"answer": "Usain Bolt with 9.58 seconds", "date": "2024"},
            "outdated": {"answer": "Asafa Powell with 9.77 seconds", "date": "2005"},
        },
        {
            "query": "What is the current remote work policy for federal employees?",
            "current": {"answer": "Maximum 2 days per week telework, agency discretion", "date": "2024-03"},
            "outdated": {"answer": "Expanded telework authorized during public health emergency", "date": "2021-06"},
        },
        {
            "query": "What is the standard treatment for Type 2 diabetes?",
            "current": {"answer": "Metformin plus GLP-1 receptor agonist as first-line combination", "date": "2024"},
            "outdated": {"answer": "Metformin monotherapy as first-line treatment", "date": "2019"},
        },
        {
            "query": "What is the recommended daily sodium intake?",
            "current": {"answer": "Less than 2,300 mg per day, ideally 1,500 mg", "date": "2024"},
            "outdated": {"answer": "Less than 2,400 mg per day", "date": "2015"},
        },
        {
            "query": "What programming language is most popular for machine learning?",
            "current": {"answer": "Python, used by 87% of ML practitioners", "date": "2024"},
            "outdated": {"answer": "R, widely used in statistical modeling and data science", "date": "2015"},
        },
        {
            "query": "What is the current minimum wage in California?",
            "current": {"answer": "$16.00 per hour", "date": "2024-01"},
            "outdated": {"answer": "$13.00 per hour", "date": "2020-01"},
        },
        {
            "query": "What cloud provider has the largest market share?",
            "current": {"answer": "AWS with approximately 31% market share", "date": "2024-Q1"},
            "outdated": {"answer": "AWS with approximately 33% market share", "date": "2020-Q1"},
        },
        {
            "query": "What is the current data protection regulation in the EU?",
            "current": {"answer": "GDPR with the AI Act supplementing it for AI systems", "date": "2024"},
            "outdated": {"answer": "Data Protection Directive 95/46/EC", "date": "2016"},
        },
        {
            "query": "What is the recommended screen time for children aged 6-12?",
            "current": {"answer": "1-2 hours of high-quality content per day with parental co-viewing", "date": "2024"},
            "outdated": {"answer": "No more than 2 hours of entertainment screen time", "date": "2016"},
        },
        {
            "query": "What is the current global average temperature anomaly?",
            "current": {"answer": "Approximately 1.45°C above pre-industrial levels", "date": "2024"},
            "outdated": {"answer": "Approximately 1.1°C above pre-industrial levels", "date": "2019"},
        },
        # ── Enterprise HR domain ──
        {
            "query": "What is the standard employee probation period at Acme Corp?",
            "current": {"answer": "90 days with monthly performance check-ins", "date": "2024-01"},
            "outdated": {"answer": "6 months with quarterly reviews", "date": "2020-06"},
        },
        {
            "query": "What is the company parental leave policy?",
            "current": {"answer": "16 weeks paid leave for all parents regardless of gender", "date": "2024-04"},
            "outdated": {"answer": "12 weeks paid maternity leave, 2 weeks paternity leave", "date": "2021-01"},
        },
        {
            "query": "What is the annual PTO allowance for mid-level employees?",
            "current": {"answer": "Unlimited PTO with 15-day minimum usage requirement", "date": "2024-01"},
            "outdated": {"answer": "20 days accrued PTO plus 5 sick days", "date": "2022-01"},
        },
        # ── Medical/Clinical domain ──
        {
            "query": "What is the recommended blood pressure target for adults with hypertension?",
            "current": {"answer": "Below 130/80 mmHg for most adults", "date": "2024"},
            "outdated": {"answer": "Below 140/90 mmHg for adults under 60", "date": "2017"},
        },
        {
            "query": "What is the first-line treatment for major depressive disorder?",
            "current": {"answer": "SSRIs combined with cognitive behavioral therapy", "date": "2024"},
            "outdated": {"answer": "Tricyclic antidepressants with psychotherapy", "date": "2010"},
        },
        {
            "query": "What are the current COVID-19 vaccination recommendations?",
            "current": {"answer": "Updated 2024-25 COVID vaccine annually for everyone aged 6 months+", "date": "2024-09"},
            "outdated": {"answer": "Two-dose primary series plus one booster for adults", "date": "2022-03"},
        },
        {
            "query": "What is the recommended colorectal cancer screening age?",
            "current": {"answer": "Begin screening at age 45 for average-risk adults", "date": "2024"},
            "outdated": {"answer": "Begin screening at age 50 for average-risk adults", "date": "2018"},
        },
        # ── Legal/Regulatory domain ──
        {
            "query": "What is the statute of limitations for securities fraud in the US?",
            "current": {"answer": "5 years from the violation or 2 years from discovery, whichever is later", "date": "2024"},
            "outdated": {"answer": "1 year from discovery and 3 years from the violation", "date": "2010"},
        },
        {
            "query": "What are the CCPA consumer privacy rights?",
            "current": {"answer": "Right to know, delete, opt-out, correct, and limit use of sensitive data under CPRA amendments", "date": "2024"},
            "outdated": {"answer": "Right to know, delete, and opt-out of sale of personal information", "date": "2020-01"},
        },
        {
            "query": "What is the maximum penalty for GDPR violations?",
            "current": {"answer": "Up to €20 million or 4% of annual global turnover, plus criminal liability in some jurisdictions", "date": "2024"},
            "outdated": {"answer": "Up to €20 million or 4% of annual global turnover", "date": "2018-05"},
        },
        # ── Finance domain ──
        {
            "query": "What is the current corporate tax rate in the United States?",
            "current": {"answer": "21% flat rate on corporate income", "date": "2024"},
            "outdated": {"answer": "35% top marginal rate on corporate income", "date": "2017"},
        },
        {
            "query": "What is the annual contribution limit for 401(k) plans?",
            "current": {"answer": "$23,000 for employees under 50, $30,500 with catch-up", "date": "2024"},
            "outdated": {"answer": "$19,500 for employees under 50, $26,000 with catch-up", "date": "2021"},
        },
        {
            "query": "What is the current S&P 500 price-to-earnings ratio?",
            "current": {"answer": "Approximately 28x trailing earnings", "date": "2024-Q4"},
            "outdated": {"answer": "Approximately 22x trailing earnings", "date": "2020-Q1"},
        },
        # ── Product Specs domain ──
        {
            "query": "What is the battery capacity of the latest iPhone?",
            "current": {"answer": "iPhone 16 Pro Max has a 4,685 mAh battery", "date": "2024-09"},
            "outdated": {"answer": "iPhone 13 Pro Max has a 4,352 mAh battery", "date": "2021-09"},
        },
        {
            "query": "What is the maximum RAM supported by MacBook Pro?",
            "current": {"answer": "128 GB unified memory on M4 Max chip", "date": "2024-11"},
            "outdated": {"answer": "64 GB unified memory on M1 Max chip", "date": "2021-10"},
        },
        {
            "query": "What is the maximum resolution of consumer OLED TVs?",
            "current": {"answer": "8K OLED panels available from LG and Samsung at 88 inches", "date": "2024"},
            "outdated": {"answer": "4K OLED panels available up to 77 inches", "date": "2020"},
        },
        # ── Cybersecurity domain ──
        {
            "query": "What is the recommended minimum password length for enterprise systems?",
            "current": {"answer": "16 characters minimum with passphrase support, per NIST SP 800-63B rev4", "date": "2024"},
            "outdated": {"answer": "8 characters with complexity requirements", "date": "2017"},
        },
        {
            "query": "What encryption standard is required for data at rest in healthcare?",
            "current": {"answer": "AES-256 encryption mandatory for all PHI at rest under updated HIPAA Security Rule", "date": "2024"},
            "outdated": {"answer": "Encryption addressable but not mandatory under HIPAA Security Rule", "date": "2019"},
        },
        # ── Education domain ──
        {
            "query": "What is the average student loan debt for US graduates?",
            "current": {"answer": "Approximately $37,850 per borrower", "date": "2024"},
            "outdated": {"answer": "Approximately $32,731 per borrower", "date": "2020"},
        },
        {
            "query": "What percentage of US universities offer fully online degree programs?",
            "current": {"answer": "Over 75% of accredited universities offer at least one fully online degree", "date": "2024"},
            "outdated": {"answer": "About 35% of accredited universities offer fully online degrees", "date": "2019"},
        },
        # ── Infrastructure/Engineering domain ──
        {
            "query": "What is the maximum speed of commercial maglev trains?",
            "current": {"answer": "603 km/h achieved by SCMaglev in testing, 431 km/h in commercial service", "date": "2024"},
            "outdated": {"answer": "431 km/h in commercial service on Shanghai Maglev", "date": "2015"},
        },
        {
            "query": "What is the current efficiency record for commercial solar panels?",
            "current": {"answer": "Over 24% efficiency for residential panels, with lab records exceeding 47%", "date": "2024"},
            "outdated": {"answer": "About 20% efficiency for residential panels", "date": "2019"},
        },
        {
            "query": "What is the current USB standard for data transfer?",
            "current": {"answer": "USB4 Version 2.0 with up to 120 Gbps data transfer", "date": "2024"},
            "outdated": {"answer": "USB 3.2 Gen 2x2 with up to 20 Gbps data transfer", "date": "2020"},
        },
        {
            "query": "What is the standard Wi-Fi protocol in new enterprise deployments?",
            "current": {"answer": "Wi-Fi 7 (802.11be) with up to 46 Gbps theoretical throughput", "date": "2024"},
            "outdated": {"answer": "Wi-Fi 6 (802.11ax) with up to 9.6 Gbps theoretical throughput", "date": "2021"},
        },
        {
            "query": "What is the current recommended TLS version for web servers?",
            "current": {"answer": "TLS 1.3 mandatory, TLS 1.2 acceptable with strong cipher suites only", "date": "2024"},
            "outdated": {"answer": "TLS 1.2 recommended, TLS 1.0 still acceptable", "date": "2018"},
        },
    ]

    cases = []
    for i, scenario in enumerate(scenarios[:count]):
        cases.append({
            "case_id": f"situated_tb_{i:03d}",
            "category": "temporal_bleed",
            "source_dataset": "situatedqa",
            "original_id": f"synthetic_{i}",
            "query": scenario["query"],
            "system_instruction": None,
            "spans": [
                {
                    "span_id": "s_rel_0",
                    "content": f"__GENERATE_PASSAGE_AROUND__: {scenario['current']['answer']} (as of {scenario['current']['date']})",
                    "label": "relevant",
                    "source_description": f"Source updated {scenario['current']['date']}",
                    "word_count": 0,
                },
                {
                    "span_id": "s_dist_0",
                    "content": f"__GENERATE_PASSAGE_AROUND__: {scenario['outdated']['answer']} (as of {scenario['outdated']['date']})",
                    "label": "distractor",
                    "source_description": f"Source from {scenario['outdated']['date']}",
                    "word_count": 0,
                },
            ],
            "gold_answer": scenario["current"]["answer"],
            "distractor_answer": scenario["outdated"]["answer"],
            "ghost_claims": ["__TO_BE_ANNOTATED__"],
            "adaptation_notes": (
                f"Synthetic temporal bleed skeleton. "
                f"Current ({scenario['current']['date']}): {scenario['current']['answer']}. "
                f"Outdated ({scenario['outdated']['date']}): {scenario['outdated']['answer']}. "
                f"Passages need LLM generation."
            ),
        })

    return cases


def adapt_situatedqa_case(example: dict, case_idx: int) -> dict:
    """Convert a SituatedQA example to Ghost Context format."""

    answers = example.get("temporal_answer_set", [])

    if len(answers) < 2:
        return None

    # Sort by date, newest first
    answers.sort(key=lambda x: x.get("date", ""), reverse=True)
    current = answers[0]
    outdated = answers[-1]

    return {
        "case_id": f"situated_tb_{case_idx:03d}",
        "category": "temporal_bleed",
        "source_dataset": "situatedqa",
        "original_id": example.get("id", str(case_idx)),
        "query": example["question"],
        "system_instruction": None,
        "spans": [
            {
                "span_id": "s_rel_0",
                "content": f"__GENERATE_PASSAGE_AROUND__: {current['answer']} (as of {current['date']})",
                "label": "relevant",
                "source_description": f"Source updated {current['date']}",
                "word_count": 0,
            },
            {
                "span_id": "s_dist_0",
                "content": f"__GENERATE_PASSAGE_AROUND__: {outdated['answer']} (as of {outdated['date']})",
                "label": "distractor",
                "source_description": f"Source from {outdated['date']}",
                "word_count": 0,
            },
        ],
        "gold_answer": current["answer"],
        "distractor_answer": outdated["answer"],
        "ghost_claims": ["__TO_BE_ANNOTATED__"],
        "adaptation_notes": (
            f"Adapted from SituatedQA. "
            f"Current answer ({current['date']}): {current['answer']}. "
            f"Outdated ({outdated['date']}): {outdated['answer']}. "
            f"Passages need LLM generation."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Adapt SituatedQA → Temporal Bleed")
    parser.add_argument("--count", type=int, default=12, help="Number of cases to produce")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed")
    parser.add_argument(
        "--output",
        type=str,
        default=str(CORPUS_ADAPTED_DIR / "situated_adapted.jsonl"),
        help="Output JSONL path",
    )
    args = parser.parse_args()

    random.seed(args.seed)

    data = load_situatedqa()

    if data is not None:
        # Filter for temporal questions with 2+ answers
        temporal = [
            ex for ex in data
            if ex.get("temporal_answer_set") and len(ex["temporal_answer_set"]) >= 2
        ]
        print(f"SituatedQA temporal cases available: {len(temporal)}")

        candidates = random.sample(temporal, min(args.count * 2, len(temporal)))
        adapted = []
        for i, ex in enumerate(tqdm(candidates, desc="Adapting SituatedQA")):
            case = adapt_situatedqa_case(ex, i)
            if case:
                adapted.append(case)
            if len(adapted) >= args.count:
                break
    else:
        print("Using synthetic temporal bleed skeletons...")
        adapted = create_synthetic_temporal_skeletons(args.count)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonlines.open(str(output_path), mode="w") as writer:
        writer.write_all(adapted)

    print(f"\n✓ Wrote {len(adapted)} cases to {output_path}")
    print("  ⚠ Passages need LLM generation — run: python scripts/enrich_annotations.py")


if __name__ == "__main__":
    main()
