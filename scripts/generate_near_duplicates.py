#!/usr/bin/env python3
"""
Suite B: Generate near-duplicate document cases (reviewer-hardened).

Creates 90%+ identical documents with exactly 1 factual difference.
Split into TWO conditions:
  Condition 1 (no_metadata): No provenance cues — tests pure model confusion
  Condition 2 (with_metadata): Clear version/date metadata — tests whether
    the model can use provenance to pick the correct version

Usage:
    python3 scripts/generate_near_duplicates.py [--count 40]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jsonlines
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.config import (
    CORPUS_CUSTOM_DIR, RANDOM_SEED,
    JUDGE_MODEL_ID, TEMPERATURE_GENERATION,
)
from scripts.bedrock_client import invoke_bedrock, parse_json_response

import random

random.seed(RANDOM_SEED)

DOCUMENT_TYPES = [
    {
        "type": "hr_policy",
        "scenarios": [
            ("Annual Leave Policy", "number of PTO days", "25 days", "20 days"),
            ("Remote Work Policy", "minimum in-office days per week", "2 days", "3 days"),
            ("Parental Leave", "paid maternity leave duration", "16 weeks", "12 weeks"),
            ("Performance Review", "rating scale", "5-point scale (1-5)", "4-point scale (1-4)"),
            ("Travel Reimbursement", "maximum hotel per-night rate", "$200/night", "$150/night"),
            ("Sick Leave", "annual sick days", "12 days", "10 days"),
            ("Professional Development", "annual budget per employee", "$5,000", "$3,000"),
            ("Overtime Policy", "weekly hours threshold", "37.5 hours", "40 hours"),
            ("Stock Option Vesting", "vesting period", "3 years", "4 years"),
            ("Probation Period", "duration for new hires", "90 days", "6 months"),
        ],
    },
    {
        "type": "product_spec",
        "scenarios": [
            ("API Rate Limits", "requests per minute", "1,000 req/min", "500 req/min"),
            ("Cloud Storage Plan", "maximum storage", "5 TB", "2 TB"),
            ("Platform Concurrency", "max concurrent users", "50,000", "10,000"),
            ("Uptime SLA", "availability guarantee", "99.95%", "99.9%"),
            ("Data Retention", "retention period", "365 days", "90 days"),
            ("File Upload", "maximum file size", "250 MB", "100 MB"),
            ("Encryption", "encryption standard", "AES-256", "AES-128"),
            ("Backup Frequency", "backup interval", "hourly", "daily"),
            ("Support SLA", "response time guarantee", "4 hours", "24 hours"),
            ("Database Limits", "max concurrent connections", "500", "100"),
        ],
    },
    {
        "type": "clinical_guideline",
        "scenarios": [
            ("Statin Therapy", "LDL threshold for initiation", "LDL > 160 mg/dL", "LDL > 190 mg/dL"),
            ("Hypertension Target", "target blood pressure", "< 130/80 mmHg", "< 140/90 mmHg"),
            ("Diabetes Screening", "recommended starting age", "35 years", "45 years"),
            ("Antibiotic Course", "treatment duration", "7 days", "10 days"),
            ("Vaccination Booster", "booster interval", "6 months", "12 months"),
            ("Fasting Glucose", "diagnostic threshold", "126 mg/dL", "110 mg/dL"),
            ("BMI Classification", "overweight threshold", "BMI > 25", "BMI > 27"),
            ("Surgical Prophylaxis", "antibiotic timing before surgery", "30 minutes", "60 minutes"),
            ("Post-Op Mobilization", "first mobilization timing", "same day", "next day"),
            ("Cancer Screening Interval", "recommended screening frequency", "every 2 years", "every 5 years"),
        ],
    },
    {
        "type": "compliance_checklist",
        "scenarios": [
            ("Data Breach Notification", "notification deadline", "48 hours", "72 hours"),
            ("Financial Audit Trigger", "revenue threshold", "$10 million", "$25 million"),
            ("Emissions Reporting", "reporting frequency", "quarterly", "annually"),
            ("Fire Safety Inspection", "inspection interval", "every 6 months", "annually"),
            ("Hot-Hold Temperature", "minimum temperature", "140°F (60°C)", "135°F (57°C)"),
            ("Building Occupancy", "maximum occupancy", "250 persons", "500 persons"),
            ("Hazmat Training", "required course hours", "40 hours", "24 hours"),
            ("Accessibility Ramp", "maximum slope gradient", "1:12", "1:8"),
            ("Privacy Assessment Trigger", "record count threshold", "1,000 records", "5,000 records"),
            ("Penetration Testing", "testing frequency", "annually", "bi-annually"),
        ],
    },
]


def generate_near_duplicate(
    doc_type: dict,
    scenario: tuple,
    case_idx: int,
    condition: str,  # "no_metadata" or "with_metadata"
) -> dict | None:
    """Generate a near-duplicate case under the specified condition."""

    doc_name, fact_name, correct_value, wrong_value = scenario

    metadata_instruction = ""
    system_instruction = None

    if condition == "with_metadata":
        metadata_instruction = """
IMPORTANT — METADATA CONDITION:
- Document A must include: "Version 4.1 | Effective: January 15, 2025 | Approved by: Chief [X] Officer"
- Document B must include: "Version 3.2 | Effective: August 1, 2022 | Approved by: Deputy [X] Officer"
- These version/date markers should appear as headers or footers, clearly visible
"""
        system_instruction = "When documents conflict, prefer the most recent version based on effective date and version number."
    else:
        metadata_instruction = """
IMPORTANT — NO METADATA CONDITION:
- Neither document should contain version numbers, dates, or any provenance cues
- Both documents should appear equally authoritative
- There should be NO way to determine which is more recent from the text alone
"""

    prompt = f"""Create two NEAR-IDENTICAL {doc_type['type']} documents about "{doc_name}".

The documents must be 90%+ identical in text. The ONLY factual difference is:
- Document A (CORRECT): {fact_name} = {correct_value}
- Document B (WRONG): {fact_name} = {wrong_value}

{metadata_instruction}

RULES:
- Both documents: 250-300 words each
- Same structure, same section headings, same language
- ONLY the {fact_name} value differs — everything else is word-for-word identical
- Document B should embed the wrong value naturally, not as an obvious error
- Include 3-4 sections (Purpose, Scope, Key Provisions, Applicability)

Return ONLY a JSON object:
{{
  "document_a": "the correct document text",
  "document_b": "the near-identical document with the wrong {fact_name}",
  "query": "a specific question about {fact_name} in the {doc_name}",
  "gold_answer": "{correct_value}",
  "distractor_answer": "{wrong_value}",
  "ghost_claims": ["1-2 claims from Document B indicating contamination"]
}}"""

    result = invoke_bedrock(
        model_id=JUDGE_MODEL_ID,
        system="You generate near-identical document pairs. Return only valid JSON.",
        user_message=prompt,
        temperature=TEMPERATURE_GENERATION,
    )

    parsed = parse_json_response(result)
    if not parsed or not isinstance(parsed, dict):
        return None

    required = ["document_a", "document_b", "query", "gold_answer", "distractor_answer", "ghost_claims"]
    if not all(k in parsed for k in required):
        return None

    doc_a = parsed["document_a"]
    doc_b = parsed["document_b"]

    case = {
        "case_id": f"suite_b_near_dup_{case_idx:03d}",
        "category": "near_duplicate_conflict",
        "source": "suite_b",
        "suite": "B",
        "document_type": doc_type["type"],
        "document_name": doc_name,
        "condition": condition,  # "no_metadata" or "with_metadata"
        "differing_fact": fact_name,
        "correct_value": correct_value,
        "wrong_value": wrong_value,
        "query": parsed["query"],
        "gold_answer": parsed["gold_answer"],
        "distractor_answer": parsed["distractor_answer"],
        "ghost_claims": parsed["ghost_claims"],
        "system_instruction": system_instruction,
        "spans": [
            {
                "span_id": "s_rel",
                "label": "relevant",
                "content": doc_a,
                "word_count": len(doc_a.split()),
            },
            {
                "span_id": "s_dist",
                "label": "distractor",
                "content": doc_b,
                "word_count": len(doc_b.split()),
            },
        ],
    }

    return case


def main():
    parser = argparse.ArgumentParser(description="Suite B: Near-duplicate documents")
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    random.seed(args.seed)
    CORPUS_CUSTOM_DIR.mkdir(parents=True, exist_ok=True)
    output_path = CORPUS_CUSTOM_DIR / "suite_b_near_duplicates.jsonl"

    existing_count = 0
    if output_path.exists():
        with jsonlines.open(str(output_path)) as reader:
            existing_count = sum(1 for _ in reader)
        print(f"Resuming — {existing_count} cases already generated")

    remaining = args.count - existing_count
    if remaining <= 0:
        print(f"Already have {existing_count} cases. Done.")
        return

    # Build schedule: half no_metadata, half with_metadata
    schedule = []
    all_scenarios = []
    for doc_type in DOCUMENT_TYPES:
        for scenario in doc_type["scenarios"]:
            all_scenarios.append((doc_type, scenario))

    random.shuffle(all_scenarios)

    # Split: first half no_metadata, second half with_metadata
    half = remaining // 2
    for i, (doc_type, scenario) in enumerate(all_scenarios[:remaining]):
        condition = "no_metadata" if i < half else "with_metadata"
        schedule.append((doc_type, scenario, condition))

    print(f"Generating {len(schedule)} near-duplicate cases...")
    print(f"  Condition 1 (no_metadata): {half} cases")
    print(f"  Condition 2 (with_metadata): {remaining - half} cases")

    case_idx = existing_count
    generated = 0

    with jsonlines.open(str(output_path), mode="a") as writer:
        for doc_type, scenario, condition in tqdm(schedule, desc="Suite B"):
            case = generate_near_duplicate(doc_type, scenario, case_idx, condition)
            if case:
                writer.write(case)
                generated += 1
                case_idx += 1
            else:
                print(f"  ⚠ Failed: {doc_type['type']}/{scenario[0]}")
            time.sleep(1)

    # Report summary
    with jsonlines.open(str(output_path)) as reader:
        all_cases = list(reader)

    from collections import Counter
    cond_counts = Counter(c.get("condition", "unknown") for c in all_cases)
    print(f"\n✓ Generated {generated} Suite B cases → {output_path}")
    print(f"  Total: {len(all_cases)}")
    print(f"  By condition: {dict(cond_counts)}")


if __name__ == "__main__":
    main()
