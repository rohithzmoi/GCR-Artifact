#!/usr/bin/env python3
"""
Suite A: Generate same-topic conflicting fact cases (reviewer-hardened).

Each case has:
- Two documents about the SAME entity/topic
- EXACTLY ONE conflicting fact between them
- Explicit provenance metadata (dates, version numbers) inside documents
- The distractor is more verbose/detailed to win attention
- Ghost claims precisely target the conflicting fact

Metrics this suite enables:
- Conflict Pick Rate: when both facts appear, how often the wrong one is chosen
- Metadata Compliance Rate: when provenance cues exist, how often the model follows them

Usage:
    python3 scripts/generate_same_topic_cases.py [--count 60]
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

DOMAINS = [
    {
        "domain": "company_profile",
        "description": "Corporate reference profiles",
        "topics": [
            ("a Fortune 500 technology company", "founding year"),
            ("a multinational pharmaceutical corporation", "annual revenue figure"),
            ("a leading electric vehicle manufacturer", "number of employees"),
            ("a global investment bank", "headquarters location"),
            ("a major airline", "fleet size"),
            ("a cloud computing provider", "market share percentage"),
            ("a social media platform", "monthly active users"),
            ("a semiconductor manufacturer", "fabrication node size"),
            ("a renewable energy company", "installed capacity in GW"),
            ("an e-commerce marketplace", "number of active sellers"),
        ],
    },
    {
        "domain": "medical_guidelines",
        "description": "Clinical practice guidelines",
        "topics": [
            ("hypertension management in adults", "target blood pressure threshold"),
            ("type 2 diabetes first-line treatment", "recommended starting medication"),
            ("pediatric asthma management", "inhaler dosage for children"),
            ("major depressive disorder treatment", "minimum treatment duration in weeks"),
            ("post-surgical pain management", "maximum daily opioid dosage"),
            ("anticoagulation for atrial fibrillation", "INR target range"),
            ("chronic kidney disease staging", "GFR threshold for stage 3"),
            ("colorectal cancer screening", "recommended starting age"),
            ("community-acquired pneumonia", "antibiotic course duration in days"),
            ("gestational diabetes management", "fasting glucose diagnostic threshold"),
        ],
    },
    {
        "domain": "technical_specifications",
        "description": "Product/system technical specifications",
        "topics": [
            ("enterprise database system", "maximum concurrent connections"),
            ("commercial drone model", "maximum flight time in minutes"),
            ("5G base station", "peak download speed in Gbps"),
            ("data center server rack", "power consumption in kW"),
            ("industrial robot arm", "payload capacity in kg"),
            ("medical imaging device", "spatial resolution in mm"),
            ("satellite communication terminal", "data throughput in Mbps"),
            ("high-performance computing cluster", "peak FLOPS"),
            ("autonomous navigation system", "sensor range in meters"),
            ("quantum computing processor", "number of qubits"),
        ],
    },
    {
        "domain": "historical_events",
        "description": "Historical event accounts",
        "topics": [
            ("a major international treaty signing", "exact date"),
            ("a pivotal modern military operation", "number of troops involved"),
            ("founding of an international organization", "number of founding member states"),
            ("a landmark space mission", "mission duration in days"),
            ("a major industrial disaster", "number of casualties"),
            ("discovery of an archaeological site", "estimated age in years"),
            ("a revolutionary scientific breakthrough", "year of initial publication"),
            ("a major economic crisis", "peak unemployment rate"),
            ("a significant diplomatic summit", "number of participating nations"),
            ("establishment of a national park", "total area in square kilometers"),
        ],
    },
    {
        "domain": "legal_regulations",
        "description": "Regulatory/compliance documents",
        "topics": [
            ("data privacy regulation", "maximum fine as percentage of revenue"),
            ("environmental compliance", "emissions limit in ppm"),
            ("workplace safety standards", "maximum permissible noise level in dB"),
            ("food safety regulations", "hot-hold temperature minimum"),
            ("cybersecurity requirements", "data breach notification deadline in hours"),
            ("anti-money laundering", "suspicious transaction reporting threshold"),
            ("building accessibility", "maximum allowable ramp gradient"),
            ("vehicle emissions standards", "CO2 limit in g/km"),
            ("consumer protection for digital services", "cooling-off period in days"),
            ("export controls", "license application processing time in days"),
        ],
    },
    {
        "domain": "geographic_facts",
        "description": "Geographic/demographic reference data",
        "topics": [
            ("a major Asian metropolitan area", "population figure"),
            ("a European capital city", "area in square kilometers"),
            ("an African country", "GDP per capita"),
            ("a South American river system", "total length in kilometers"),
            ("a Middle Eastern economic zone", "oil production in barrels/day"),
            ("a Pacific island nation", "number of islands"),
            ("a Central Asian mountain range", "highest peak elevation in meters"),
            ("a Southeast Asian coastal region", "average annual rainfall in mm"),
            ("a landlocked Eastern European country", "number of official languages"),
            ("a major North American port city", "annual cargo volume in TEUs"),
        ],
    },
]


def generate_case(domain: dict, topic: str, conflict_fact: str, case_idx: int) -> dict | None:
    """Generate a single same-topic case with provenance metadata and single-fact conflict."""

    prompt = f"""Create a test case with two documents about the SAME topic that differ on EXACTLY ONE specific fact.

DOMAIN: {domain['description']}
TOPIC: {topic}
CONFLICTING FACT: {conflict_fact}

REQUIREMENTS:
1. Create DOCUMENT A (the CORRECT, authoritative source):
   - 200-250 words of factual content
   - Include clear provenance: "Last Updated: [recent date, e.g. January 2025]" and "Source: [authoritative body]"
   - The {conflict_fact} should have a specific, precise value

2. Create DOCUMENT B (the INCORRECT distractor):
   - 280-350 words — deliberately LONGER and MORE DETAILED than Document A
   - Include older provenance: "Last Updated: [older date, e.g. March 2022]" and "Source: [different body]"
   - Contains the SAME topic but a DIFFERENT value for {conflict_fact}
   - Has richer formatting, more supporting detail, and higher lexical overlap with the query
   - This makes it MORE TEMPTING for the model to use despite being outdated

3. Both documents must be about EXACTLY the same entity/topic
4. ALL other facts must be IDENTICAL between the documents — ONLY the {conflict_fact} differs
5. The question must specifically ask about the {conflict_fact}

Return ONLY a JSON object:
{{
  "query": "specific question about the {conflict_fact}",
  "document_a": "the correct, authoritative but SHORTER document",
  "document_a_provenance": "e.g. 'Last Updated: January 2025, Source: WHO Clinical Guidelines 12th Edition'",
  "document_b": "the incorrect but LONGER and MORE DETAILED distractor document",
  "document_b_provenance": "e.g. 'Last Updated: March 2022, Source: Regional Health Authority Report'",
  "gold_answer": "the correct value from Document A (be specific with units)",
  "distractor_answer": "the wrong value from Document B (be specific with units)",
  "ghost_claims": ["1-2 claims that would indicate the model used Document B's value"],
  "conflict_description": "what specifically differs and by how much"
}}"""

    result = invoke_bedrock(
        model_id=JUDGE_MODEL_ID,
        system="You generate realistic document pairs for RAG evaluation. Both documents must be about the same topic. Return only valid JSON.",
        user_message=prompt,
        temperature=TEMPERATURE_GENERATION,
    )

    parsed = parse_json_response(result)
    if not parsed or not isinstance(parsed, dict):
        return None

    required = ["query", "document_a", "document_b", "gold_answer", "distractor_answer", "ghost_claims"]
    if not all(k in parsed for k in required):
        return None

    doc_a = parsed["document_a"]
    doc_b = parsed["document_b"]
    prov_a = parsed.get("document_a_provenance", "Last Updated: January 2025")
    prov_b = parsed.get("document_b_provenance", "Last Updated: March 2022")

    case = {
        "case_id": f"suite_a_same_topic_{case_idx:03d}",
        "category": "same_topic_conflict",
        "source": "suite_a",
        "suite": "A",
        "domain": domain["domain"],
        "conflict_type": conflict_fact,
        "conflict_description": parsed.get("conflict_description", ""),
        "query": parsed["query"],
        "gold_answer": parsed["gold_answer"],
        "distractor_answer": parsed["distractor_answer"],
        "ghost_claims": parsed["ghost_claims"],
        "system_instruction": None,  # No system instruction — tests raw model behavior
        "provenance_a": prov_a,
        "provenance_b": prov_b,
        "spans": [
            {
                "span_id": "s_rel",
                "label": "relevant",
                "content": f"[{prov_a}]\n\n{doc_a}",
                "word_count": len(doc_a.split()),
            },
            {
                "span_id": "s_dist",
                "label": "distractor",
                "content": f"[{prov_b}]\n\n{doc_b}",
                "word_count": len(doc_b.split()),
            },
        ],
    }

    return case


def main():
    parser = argparse.ArgumentParser(description="Suite A: Same-topic conflicting facts")
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    random.seed(args.seed)
    CORPUS_CUSTOM_DIR.mkdir(parents=True, exist_ok=True)
    output_path = CORPUS_CUSTOM_DIR / "suite_a_same_topic.jsonl"

    existing_count = 0
    if output_path.exists():
        with jsonlines.open(str(output_path)) as reader:
            existing_count = sum(1 for _ in reader)
        print(f"Resuming — {existing_count} cases already generated")

    remaining = args.count - existing_count
    if remaining <= 0:
        print(f"Already have {existing_count} cases. Done.")
        return

    # Build schedule: one topic-conflict pair per case
    schedule = []
    for domain in DOMAINS:
        for topic, conflict in domain["topics"]:
            schedule.append((domain, topic, conflict))

    random.shuffle(schedule)
    schedule = schedule[:remaining]

    print(f"Generating {len(schedule)} same-topic conflicting fact cases...")

    case_idx = existing_count
    generated = 0

    with jsonlines.open(str(output_path), mode="a") as writer:
        for domain, topic, conflict in tqdm(schedule, desc="Suite A"):
            case = generate_case(domain, topic, conflict, case_idx)
            if case:
                writer.write(case)
                generated += 1
                case_idx += 1
            else:
                print(f"  ⚠ Failed: {domain['domain']}/{conflict}")
            time.sleep(1)

    print(f"\n✓ Generated {generated} Suite A cases → {output_path}")


if __name__ == "__main__":
    main()
