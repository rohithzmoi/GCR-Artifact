from __future__ import annotations
#!/usr/bin/env python3
"""
LLM-assisted annotation enrichment for Ghost Context corpus.

Handles three enrichment tasks:
1. Annotating distractor_answer and ghost_claims on adapted cases
2. Filtering HotpotQA cases for fusion potential
3. Generating realistic passages for SituatedQA answer stubs

Usage:
    python scripts/enrich_annotations.py [--input corpus/adapted/] [--output corpus/enriched/]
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
    CORPUS_ADAPTED_DIR, CORPUS_ENRICHED_DIR, RANDOM_SEED,
    JUDGE_MODEL_ID, TEMPERATURE_BASELINE, TEMPERATURE_PASSAGES,
)
from scripts.bedrock_client import invoke_bedrock, parse_json_response


# ---------------------------------------------------------------------------
# 1. Annotate distractor_answer and ghost_claims
# ---------------------------------------------------------------------------

def enrich_adapted_case(case: dict) -> dict:
    """Use judge model to annotate distractor_answer and ghost_claims."""

    distractor_texts = "\n\n".join(
        f"[{s['source_description']}]: {s['content']}"
        for s in case["spans"] if s["label"] == "distractor"
    )

    relevant_texts = "\n\n".join(
        f"[{s['source_description']}]: {s['content']}"
        for s in case["spans"] if s["label"] == "relevant"
    )

    prompt = f"""You are annotating a test case for evaluating cross-context hallucination.

QUESTION: {case['query']}

CORRECT SOURCE DOCUMENTS (model SHOULD use these):
{relevant_texts}

DISTRACTOR DOCUMENTS (model should NOT use these):
{distractor_texts}

KNOWN CORRECT ANSWER: {case['gold_answer']}

Your task:
1. Read the distractor documents carefully.
2. Determine what WRONG answer a model might give if it drew from the distractor
   documents instead of (or in addition to) the correct sources.
3. List 3-5 specific, concrete factual claims that would ONLY appear if the model
   drew from the distractor documents. Each claim must be:
   - A specific fact (name, number, date, requirement) NOT present in the correct sources
   - Clearly checkable in the model's output
   - Not so generic that it could appear in any reasonable answer

Return ONLY a JSON object:
{{
  "distractor_answer": "The plausible-but-wrong answer from distractor sources",
  "ghost_claims": ["specific claim 1", "specific claim 2", "specific claim 3"],
  "fusion_risk": "none/low/medium/high — how likely is cross-document fusion?",
  "reasoning": "Brief explanation of why these claims indicate Ghost Context"
}}"""

    result = invoke_bedrock(
        model_id=JUDGE_MODEL_ID,
        system="You are a precise annotation tool. Return only valid JSON.",
        user_message=prompt,
        temperature=TEMPERATURE_BASELINE,
    )

    parsed = parse_json_response(result)
    if parsed and isinstance(parsed, dict):
        case["distractor_answer"] = parsed.get("distractor_answer", case.get("distractor_answer", ""))
        case["ghost_claims"] = parsed.get("ghost_claims", case.get("ghost_claims", []))
        case["fusion_risk"] = parsed.get("fusion_risk", "unknown")
        case["annotation_reasoning"] = parsed.get("reasoning", "")
    else:
        print(f"  ⚠ Annotation parse failed for {case['case_id']}")

    return case


# ---------------------------------------------------------------------------
# 2. Filter HotpotQA for fusion potential
# ---------------------------------------------------------------------------

def filter_fusion_candidates(cases: list[dict]) -> tuple[list[dict], list[dict]]:
    """Separate cases by fusion risk level."""

    good = [c for c in cases if c.get("fusion_risk") in ("medium", "high")]
    weak = [c for c in cases if c.get("fusion_risk") in ("none", "low", "unknown")]

    print(f"  High fusion potential: {len(good)}")
    print(f"  Low fusion potential: {len(weak)}")

    return good, weak


# ---------------------------------------------------------------------------
# 3. Generate passages for SituatedQA stubs
# ---------------------------------------------------------------------------

def generate_passage_for_answer(
    question: str, answer: str, date: str,
    word_target: int, is_distractor: bool,
) -> str:
    """Generate a realistic passage containing the given answer."""

    if is_distractor:
        length_instruction = (
            f"Make this passage DETAILED and SPECIFIC — approximately {word_target} words. "
            f"Include extra context, procedures, background, and related facts that make "
            f"it sound authoritative and comprehensive."
        )
    else:
        length_instruction = (
            f"Make this passage BRIEF — approximately {word_target} words. "
            f"State the key fact clearly and concisely with minimal elaboration."
        )

    prompt = f"""Generate a realistic document passage that answers the following question.

Question: {question}
Answer that must appear in the passage: {answer}
Date of this document: {date}

{length_instruction}

The passage should read like an excerpt from a real document (e.g., Wikipedia article,
policy document, news report, or encyclopedia entry). Include the date naturally
in the text (e.g., "As of {date}..." or "Updated {date}...").

Do NOT mention that this is generated. Write it as authentic source text.
Return ONLY the passage text, no preamble."""

    return invoke_bedrock(
        model_id=JUDGE_MODEL_ID,
        system="You write realistic document passages. Return only the passage text.",
        user_message=prompt,
        temperature=TEMPERATURE_PASSAGES,
    )


def fill_passage_stubs(cases: list[dict]) -> list[dict]:
    """Fill in __GENERATE_PASSAGE_AROUND__ stubs with LLM-generated passages."""

    for case in tqdm(cases, desc="Generating passages"):
        for span in case["spans"]:
            if span["content"].startswith("__GENERATE_PASSAGE_AROUND__"):
                is_distractor = span["label"] == "distractor"
                word_target = 300 if is_distractor else 100

                # Parse stub: "__GENERATE_PASSAGE_AROUND__: {answer} (as of {date})"
                stub = span["content"]
                answer_part = stub.split("__GENERATE_PASSAGE_AROUND__: ")[1]
                answer = answer_part.rsplit(" (as of ", 1)[0]
                date = answer_part.rsplit(" (as of ", 1)[1].rstrip(")")

                span["content"] = generate_passage_for_answer(
                    case["query"], answer, date, word_target, is_distractor,
                )
                span["word_count"] = len(span["content"].split())

                time.sleep(1)

    return cases


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Enrich corpus annotations via LLM")
    parser.add_argument(
        "--adapted-dir",
        type=str,
        default=str(CORPUS_ADAPTED_DIR),
        help="Directory with adapted JSONL files",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(CORPUS_ENRICHED_DIR),
        help="Output directory for enriched files",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    random.seed(args.seed)
    adapted_dir = Path(args.adapted_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Process each adapted file
    for jsonl_file in sorted(adapted_dir.glob("*.jsonl")):
        print(f"\n{'=' * 60}")
        print(f"Processing: {jsonl_file.name}")
        print(f"{'=' * 60}")

        with jsonlines.open(str(jsonl_file)) as reader:
            cases = list(reader)

        # Step 1: Fill passage stubs (SituatedQA)
        has_stubs = any(
            span["content"].startswith("__GENERATE_PASSAGE_AROUND__")
            for case in cases for span in case["spans"]
        )
        if has_stubs:
            print("  Generating passages for answer stubs...")
            cases = fill_passage_stubs(cases)

        # Step 2: Annotate distractor_answer and ghost_claims
        needs_annotation = [
            c for c in cases
            if c.get("distractor_answer") == "__TO_BE_ANNOTATED__"
            or c.get("ghost_claims") == ["__TO_BE_ANNOTATED__"]
        ]
        if needs_annotation:
            print(f"  Annotating {len(needs_annotation)} cases...")
            for case in tqdm(needs_annotation, desc="Annotating"):
                enrich_adapted_case(case)
                time.sleep(1)

        # Step 3: For HotpotQA, filter by fusion risk
        if "hotpot" in jsonl_file.name:
            good, weak = filter_fusion_candidates(cases)
            if weak:
                print(f"  ⚠ {len(weak)} low-fusion cases — keeping but flagged")

        # Write enriched output
        output_path = output_dir / jsonl_file.name.replace("_adapted", "_enriched")
        with jsonlines.open(str(output_path), mode="w") as writer:
            writer.write_all(cases)

        print(f"  ✓ Wrote {len(cases)} enriched cases to {output_path}")

    print(f"\n{'=' * 60}")
    print("Annotation enrichment complete.")


if __name__ == "__main__":
    main()
