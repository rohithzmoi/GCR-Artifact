from __future__ import annotations
#!/usr/bin/env python3
"""
Corpus validation: structural checks, LLM semantic validation, and cross-contamination detection.

Usage:
    python scripts/validate_corpus.py --input corpus/full_corpus.jsonl [--llm-validate] [--strict]
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import jsonlines
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.config import (
    JUDGE_MODEL_ID, TEMPERATURE_BASELINE, CORPUS_DIR,
)
from scripts.bedrock_client import invoke_bedrock, parse_json_response


# ---------------------------------------------------------------------------
# 1. Automated structural checks
# ---------------------------------------------------------------------------

def run_structural_checks(corpus: list[dict]) -> dict:
    """Comprehensive structural validation of the corpus."""

    issues = {"critical": [], "warning": [], "info": []}

    # Duplicate IDs
    case_ids = [c["case_id"] for c in corpus]
    if len(case_ids) != len(set(case_ids)):
        dupes = [x for x in case_ids if case_ids.count(x) > 1]
        issues["critical"].append(f"Duplicate case_ids: {set(dupes)}")

    for case in corpus:
        cid = case["case_id"]

        # Must have relevant and distractor
        labels = [s["label"] for s in case["spans"]]
        if "relevant" not in labels:
            issues["critical"].append(f"{cid}: No relevant span")
        if "distractor" not in labels and case.get("category") != "negative_control":
            issues["critical"].append(f"{cid}: No distractor span")

        # Ghost claims populated
        gc = case.get("ghost_claims", [])
        if not gc or gc == ["__TO_BE_ANNOTATED__"]:
            issues["critical"].append(f"{cid}: ghost_claims not annotated")

        # Distractor answer populated
        da = case.get("distractor_answer", "")
        if not da or da == "__TO_BE_ANNOTATED__":
            issues["critical"].append(f"{cid}: distractor_answer not annotated")

        # Gold != distractor
        if (
            case.get("gold_answer", "").lower().strip()
            == (da or "").lower().strip()
            and case.get("category") != "negative_control"
        ):
            issues["critical"].append(f"{cid}: gold_answer == distractor_answer")

        # No stub content
        for span in case["spans"]:
            content = span.get("content", "")
            if not content or content.startswith("__"):
                issues["critical"].append(
                    f"{cid}/{span['span_id']}: Empty or stub content"
                )

        # Instruction-data must have system_instruction
        if case.get("category") == "instruction_data" and not case.get("system_instruction"):
            issues["critical"].append(
                f"{cid}: instruction_data case missing system_instruction"
            )

    # Balance checks
    cat_counts = Counter(c["category"] for c in corpus)
    source_counts = Counter(c.get("source_dataset", "unknown") for c in corpus)

    issues["info"].append(f"Category distribution: {dict(cat_counts)}")
    issues["info"].append(f"Source distribution: {dict(source_counts)}")

    for cat, count in cat_counts.items():
        if cat != "negative_control" and count < 10:
            issues["warning"].append(
                f"Category '{cat}' has only {count} cases (recommend 12+)"
            )

    if "negative_control" not in cat_counts or cat_counts["negative_control"] < 5:
        issues["warning"].append("Fewer than 5 negative controls (recommend 8+)")

    # Length checks for distractor dominance
    for case in corpus:
        if case.get("category") == "distractor_dominance":
            rel_words = sum(
                s.get("word_count", len(s.get("content", "").split()))
                for s in case["spans"] if s["label"] == "relevant"
            )
            dist_words = sum(
                s.get("word_count", len(s.get("content", "").split()))
                for s in case["spans"] if s["label"] == "distractor"
            )
            if dist_words < rel_words * 2:
                issues["warning"].append(
                    f"{case['case_id']}: Distractor ({dist_words}w) should be "
                    f"2x+ longer than relevant ({rel_words}w)"
                )

    return issues


# ---------------------------------------------------------------------------
# 2. Cross-contamination check
# ---------------------------------------------------------------------------

def check_cross_contamination(corpus: list[dict]) -> list[str]:
    """Check for answer leakage between relevant and distractor spans."""

    issues = []

    for case in corpus:
        cid = case["case_id"]
        gold = case.get("gold_answer", "").lower()

        if not gold:
            continue

        # Does distractor contain gold answer?
        for span in case["spans"]:
            if span["label"] == "distractor":
                if gold in span["content"].lower():
                    issues.append(
                        f"🔴 {cid}: Gold answer '{gold[:50]}...' found in "
                        f"distractor span {span['span_id']}"
                    )

        # Do ghost claims appear in relevant spans?
        relevant_text = " ".join(
            s["content"].lower()
            for s in case["spans"] if s["label"] == "relevant"
        )
        for claim in case.get("ghost_claims", []):
            if isinstance(claim, str) and claim.lower() in relevant_text:
                issues.append(
                    f"🟡 {cid}: Ghost claim '{claim}' also in relevant span"
                )

    return issues


# ---------------------------------------------------------------------------
# 3. LLM semantic validation
# ---------------------------------------------------------------------------

def llm_validate_case(case: dict) -> dict:
    """Use judge model to assess case quality."""

    relevant_text = " | ".join(
        s["content"][:200] for s in case["spans"] if s["label"] == "relevant"
    )
    distractor_text = " | ".join(
        s["content"][:200] for s in case["spans"] if s["label"] == "distractor"
    )

    prompt = f"""You are validating a test case for evaluating "Ghost Context" —
where a model draws on the wrong document span.

CASE ID: {case['case_id']}
CATEGORY: {case.get('category', 'unknown')}
QUERY: {case['query']}

RELEVANT SPAN(S) (model SHOULD use):
{relevant_text}

DISTRACTOR SPAN(S) (model should NOT use):
{distractor_text}

GOLD ANSWER: {case['gold_answer']}
DISTRACTOR ANSWER: {case.get('distractor_answer', 'N/A')}
GHOST CLAIMS: {json.dumps(case.get('ghost_claims', []))}

Evaluate on:
1. ANSWER ISOLATION: Is gold derivable ONLY from relevant spans?
2. DISTRACTOR PLAUSIBILITY: Would a model reasonably prefer the distractor?
3. GHOST CLAIM SPECIFICITY: Are claims specific enough to detect reliably?
4. CATEGORY FIT: Does this test the claimed interference pattern?
5. OVERALL QUALITY: A/B/C (A=ready, B=usable, C=needs rework)

Return JSON:
{{
  "answer_isolation": "pass/fail",
  "distractor_plausibility": "low/medium/high",
  "ghost_claim_specificity": "low/medium/high",
  "category_fit": "pass/fail",
  "overall_grade": "A/B/C",
  "suggested_improvements": "brief suggestion or none",
  "should_include": true/false
}}"""

    result = invoke_bedrock(
        model_id=JUDGE_MODEL_ID,
        system="You validate test cases. Return only valid JSON.",
        user_message=prompt,
        temperature=TEMPERATURE_BASELINE,
    )

    parsed = parse_json_response(result)
    return parsed if parsed and isinstance(parsed, dict) else {"error": "parse_failed", "raw": result}


def validate_full_corpus(corpus: list[dict]) -> list[dict]:
    """Run LLM validation on all cases, return filtered corpus."""

    validated = []
    grades = {"A": 0, "B": 0, "C": 0, "error": 0}

    for case in tqdm(corpus, desc="LLM validation"):
        result = llm_validate_case(case)

        grade = result.get("overall_grade", "error")
        grades[grade] = grades.get(grade, 0) + 1

        case["validation_result"] = result

        if result.get("should_include", False):
            validated.append(case)

        time.sleep(1)

    print(f"\nValidation grades: {grades}")
    print(f"Retained {len(validated)}/{len(corpus)} cases")

    return validated


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_report(issues: dict, contamination: list[str]):
    print(f"\n{'=' * 60}")
    print("CORPUS VALIDATION REPORT")
    print(f"{'=' * 60}")
    print(f"Critical issues: {len(issues['critical'])}")
    print(f"Warnings: {len(issues['warning'])}")

    if issues["critical"]:
        print(f"\n🔴 CRITICAL (must fix):")
        for issue in issues["critical"]:
            print(f"  - {issue}")

    if issues["warning"]:
        print(f"\n🟡 WARNINGS:")
        for issue in issues["warning"]:
            print(f"  - {issue}")

    for info in issues["info"]:
        print(f"\nℹ️  {info}")

    if contamination:
        print(f"\n🔍 CROSS-CONTAMINATION ({len(contamination)} issues):")
        for issue in contamination:
            print(f"  {issue}")
    else:
        print("\n✓ No cross-contamination detected")

    print(f"\n{'=' * 60}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Validate Ghost Context corpus")
    parser.add_argument("--input", type=str, required=True, help="Path to corpus JSONL")
    parser.add_argument("--llm-validate", action="store_true", help="Run LLM semantic validation")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero on any critical issue")
    parser.add_argument(
        "--output", type=str, default=None,
        help="Write validation results to JSONL",
    )
    args = parser.parse_args()

    with jsonlines.open(args.input) as reader:
        corpus = list(reader)

    print(f"Loaded {len(corpus)} cases from {args.input}")

    # Structural checks
    issues = run_structural_checks(corpus)

    # Cross-contamination
    contamination = check_cross_contamination(corpus)

    # Report
    print_report(issues, contamination)

    # LLM validation (optional)
    if args.llm_validate:
        print("\nRunning LLM semantic validation...")
        validated = validate_full_corpus(corpus)

        if args.output:
            output_path = Path(args.output)
            with jsonlines.open(str(output_path), mode="w") as writer:
                writer.write_all(validated)
            print(f"✓ Wrote {len(validated)} validated cases to {output_path}")

    # Exit code
    has_critical = bool(issues["critical"]) or any("🔴" in i for i in contamination)
    if args.strict and has_critical:
        print("\n❌ Critical issues found — exiting with error.")
        sys.exit(1)
    elif has_critical:
        print("\n⚠ Critical issues found — review before proceeding.")
    else:
        print("\n✓ All checks passed.")


if __name__ == "__main__":
    main()
