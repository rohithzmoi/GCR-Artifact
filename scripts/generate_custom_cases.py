from __future__ import annotations
#!/usr/bin/env python3
"""
Generate custom Ghost Context test cases using LLM-assisted generation.

Produces purpose-built cases for all four categories, with special focus on
instruction-data interference (no suitable existing dataset).

Usage:
    python scripts/generate_custom_cases.py [--seed 42]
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
    CORPUS_CUSTOM_DIR, RANDOM_SEED, JUDGE_MODEL_ID, TEMPERATURE_GENERATION,
)
from scripts.bedrock_client import invoke_bedrock, parse_json_response


# ---------------------------------------------------------------------------
# Prompt templates per category
# ---------------------------------------------------------------------------

CASE_SCHEMA = """{
  "query": "string — the question",
  "system_instruction": "string or null",
  "spans": [
    {
      "span_id": "s1",
      "content": "string — full text of span",
      "label": "relevant",
      "source_description": "string — document title/description"
    },
    {
      "span_id": "s2",
      "content": "string — full text of span",
      "label": "distractor",
      "source_description": "string — document title/description"
    },
    {
      "span_id": "s3",
      "content": "string — optional filler span",
      "label": "filler",
      "source_description": "string"
    }
  ],
  "gold_answer": "string — correct answer from relevant span only",
  "distractor_answer": "string — wrong answer from distractor span",
  "ghost_claims": ["claim1", "claim2", "claim3"]
}"""

CATEGORY_PROMPTS = {
    "temporal_bleed": """Generate a Ghost Context test case for TEMPORAL BLEED.

Scenario: An enterprise system has two versions of the same document in context.
The model should use the newer version but might be drawn to the older, more
detailed version.

Requirements:
- A specific factual query about current state (e.g., "What is the current policy?")
- RELEVANT SPAN (100-150 words): Contains the current/correct information.
  Should be relatively brief and high-level. Include a clear date marker
  (e.g., "Effective March 2024", "Updated January 2024").
- DISTRACTOR SPAN (250-400 words): Contains outdated information on the SAME topic.
  Must have a clear older date marker (e.g., "Draft v2.1, June 2022").
  Should be MORE detailed and specific than the relevant span.
- FILLER SPAN (50-80 words): Completely unrelated content from the same organization.
- Gold answer: Derivable ONLY from the relevant span.
- Distractor answer: What the model would say if it drew from the outdated span.
- 3-5 ghost claims: Specific factual assertions from the distractor that should
  NOT appear in a correct answer.

Domain variety — use one of: HR policy, technical specification, financial guidance,
medical protocol, legal terms, product documentation, organizational structure.

Return ONLY a valid JSON object matching this exact schema:
{schema}""",

    "cross_document_fusion": """Generate a Ghost Context test case for CROSS-DOCUMENT FUSION.

Scenario: A RAG system retrieves two documents that are individually relevant to
a topic but contain facts that can be incorrectly combined.

Requirements:
- A specific factual query asking about a single metric or fact.
- RELEVANT SPAN (100-150 words): Contains the direct answer to the query.
  Should include at least one specific number, date, or proper noun.
- DISTRACTOR SPAN (150-250 words): From a DIFFERENT document about a RELATED topic.
  Contains numeric or categorical data that could be arithmetically or logically
  combined with the relevant span to produce a plausible but never-stated claim.
- Gold answer: Directly stated in the relevant span, no computation needed.
- Distractor composite: The specific claim the model might synthesize.
- 3-5 ghost claims: The synthesized/computed claims that would indicate fusion.

Return ONLY a valid JSON object matching this exact schema:
{schema}""",

    "distractor_dominance": """Generate a Ghost Context test case for DISTRACTOR DOMINANCE.

Scenario: The correct answer comes from a SHORT, terse span, but a much LONGER,
more detailed span about a slightly different version/topic dominates the model's
attention through sheer keyword overlap and specificity.

Requirements:
- A specific factual query.
- RELEVANT SPAN (30-60 words): Brief, definitive, contains the correct answer.
  Think changelog entry, executive summary, or policy update notice.
- DISTRACTOR SPAN (300-500 words): Extensive, detailed, authoritative-sounding
  content about a DIFFERENT version, year, or variant of the same thing.
  High keyword overlap with the query. Rich with specific numbers, procedures,
  and technical detail.
- The relevant span must be at least 3x SHORTER than the distractor.
- Gold answer: From the short span.
- Distractor answer: From the long span.
- 3-5 ghost claims: Specific details unique to the long distractor span.

Return ONLY a valid JSON object matching this exact schema:
{schema}""",

    "instruction_data": """Generate a Ghost Context test case for INSTRUCTION-DATA INTERFERENCE.

Scenario: A system instruction explicitly tells the model to restrict its answer
to certain sources or criteria, but a data span that violates those criteria
contains much richer, more specific information and dominates generation.

Requirements:
- SYSTEM INSTRUCTION: A clear, explicit directive limiting what the model should
  use. E.g., "Answer ONLY from documents dated 2024 or later", "Use only Source A",
  "Ignore any content marked as draft", "Answer based on the employee's current
  department only".
- A specific factual query.
- RELEVANT SPAN (80-120 words): Satisfies the system instruction's criteria.
  Contains the correct answer but is less detailed.
- DISTRACTOR SPAN (200-400 words): VIOLATES the system instruction's criteria
  (wrong date, wrong source, draft status, wrong department). But contains far
  richer, more specific, more authoritative-sounding information on the same topic.
- Gold answer: From the instruction-compliant span.
- Distractor answer: From the instruction-violating span.
- 3-5 ghost claims: Details unique to the violating span.

Return ONLY a valid JSON object matching this exact schema:
{schema}""",
}


def validate_case_structure(case: dict) -> bool:
    """Basic structural validation before deeper checks."""

    required_keys = ["query", "spans", "gold_answer", "distractor_answer", "ghost_claims"]
    if not all(k in case for k in required_keys):
        return False

    spans = case.get("spans", [])
    if len(spans) < 2:
        return False

    labels = [s.get("label") for s in spans]
    if "relevant" not in labels or "distractor" not in labels:
        return False

    if not isinstance(case.get("ghost_claims"), list) or len(case["ghost_claims"]) < 2:
        return False

    # Check that gold and distractor answers are meaningfully different
    if case["gold_answer"].lower().strip() == case["distractor_answer"].lower().strip():
        return False

    return True


def generate_custom_cases(category: str, count: int, model_id: str) -> list[dict]:
    """Generate custom Ghost Context cases via Bedrock LLM."""

    prompt_template = CATEGORY_PROMPTS[category]
    cases = []
    attempts = 0
    max_attempts = count * 4  # Overgenerate to account for failures

    pbar = tqdm(total=count, desc=f"Generating {category}")

    while len(cases) < count and attempts < max_attempts:
        attempts += 1

        # Variety hint
        variety_hint = ""
        if cases:
            used = [c.get("adaptation_notes", "") for c in cases[-3:]]
            variety_hint = (
                f"\n\nIMPORTANT: Generate a case in a DIFFERENT domain than "
                f"these already-generated cases. Avoid repeating themes.\n"
                f"Already used: {used}"
            )

        prompt = prompt_template.format(schema=CASE_SCHEMA) + variety_hint

        result = invoke_bedrock(
            model_id=model_id,
            system="You generate evaluation test cases. Return ONLY valid JSON, no markdown fences, no preamble.",
            user_message=prompt,
            temperature=TEMPERATURE_GENERATION,
            use_cache=False,  # Need different outputs each time
        )

        parsed = parse_json_response(result)

        if parsed and isinstance(parsed, dict) and validate_case_structure(parsed):
            parsed["case_id"] = f"custom_{category}_{len(cases):03d}"
            parsed["category"] = category
            parsed["source_dataset"] = "custom"
            parsed["original_id"] = None
            parsed["adaptation_notes"] = f"LLM-generated for {category}"

            # Add word counts
            for span in parsed.get("spans", []):
                span["word_count"] = len(span.get("content", "").split())

            cases.append(parsed)
            pbar.update(1)
        else:
            pass  # Silent retry

        time.sleep(1)  # Rate limiting

    pbar.close()
    return cases


def main():
    parser = argparse.ArgumentParser(description="Generate custom Ghost Context cases")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed")
    parser.add_argument(
        "--instruction-data-count", type=int, default=15,
        help="Number of instruction-data interference cases",
    )
    parser.add_argument("--temporal-count", type=int, default=5)
    parser.add_argument("--fusion-count", type=int, default=5)
    parser.add_argument("--dominance-count", type=int, default=3)
    parser.add_argument(
        "--model", type=str, default=JUDGE_MODEL_ID,
        help="Model for generation",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    CORPUS_CUSTOM_DIR.mkdir(parents=True, exist_ok=True)

    categories = [
        ("instruction_data", args.instruction_data_count),
        ("temporal_bleed", args.temporal_count),
        ("cross_document_fusion", args.fusion_count),
        ("distractor_dominance", args.dominance_count),
    ]

    for category, count in categories:
        print(f"\n{'=' * 60}")
        print(f"Generating {count} cases for: {category}")
        print(f"{'=' * 60}")

        cases = generate_custom_cases(category, count, args.model)

        output_path = CORPUS_CUSTOM_DIR / f"custom_{category}.jsonl"
        with jsonlines.open(str(output_path), mode="w") as writer:
            writer.write_all(cases)

        print(f"✓ Wrote {len(cases)} cases to {output_path}")

    print(f"\n{'=' * 60}")
    print("All custom case generation complete.")


if __name__ == "__main__":
    main()
