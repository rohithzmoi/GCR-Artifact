from __future__ import annotations
#!/usr/bin/env python3
"""
Compute Ghost Context metrics from detection results.

Metrics:
- Ghost Context Rate (GCR): overall, by category, by model
- Fix@1: proportion of GC cases resolved by masking top-1 distractor
- Collateral Damage Rate
- Confidence distribution
- Fisher's exact test for adapted vs custom GCR
- Determinism consistency (from triple-run data if available)

Usage:
    python scripts/compute_metrics.py [--detection-dir results/detection/]
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import jsonlines

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.config import DETECTION_DIR, METRICS_DIR


def load_detection_results(detection_dir: Path) -> dict:
    """Load all detection results, keyed by model."""
    results = {}
    for f in sorted(detection_dir.glob("*.jsonl")):
        if "agreement" in f.name:
            continue
        model_key = f.stem
        with jsonlines.open(str(f)) as reader:
            results[model_key] = list(reader)
    return results


def compute_gcr(results: list[dict]) -> dict:
    """Compute Ghost Context Rate."""
    total = len(results)
    if total == 0:
        return {"gcr": 0.0, "gc_count": 0, "total": 0}

    gc_count = sum(1 for r in results if r.get("ghost_context_detected", False))
    return {
        "gcr": round(gc_count / total, 4),
        "gc_count": gc_count,
        "total": total,
    }


def compute_gcr_by_category(results: list[dict]) -> dict:
    """GCR broken down by category."""
    by_cat = defaultdict(list)
    for r in results:
        by_cat[r.get("category", "unknown")].append(r)

    return {cat: compute_gcr(cases) for cat, cases in sorted(by_cat.items())}


def compute_fix_at_1(results: list[dict]) -> dict:
    """
    Fix@1: Of GC cases, what fraction were resolved by masking a single distractor?
    A case is "fixed" if ghost_context_detected=True in baseline,
    and ghost claims disappeared after masking.
    """
    gc_cases = [r for r in results if r.get("ghost_context_detected", False)]
    if not gc_cases:
        return {"fix_at_1": 0.0, "fixed": 0, "gc_total": 0}

    fixed = 0
    for r in gc_cases:
        detection = r.get("detection", {})
        absent = detection.get("ghost_claims_absent_in_masked", [])
        present = detection.get("ghost_claims_present_in_baseline", [])
        # Fixed if all baseline ghost claims disappeared after masking
        if present and len(absent) >= len(present):
            fixed += 1

    return {
        "fix_at_1": round(fixed / len(gc_cases), 4),
        "fixed": fixed,
        "gc_total": len(gc_cases),
    }


def compute_collateral_damage(results: list[dict]) -> dict:
    """Collateral Damage Rate: how often masking hurts the answer."""
    total = len(results)
    if total == 0:
        return {"cdr": 0.0, "damaged": 0, "total": 0}

    damaged = sum(1 for r in results if r.get("collateral_damage", False))
    return {
        "cdr": round(damaged / total, 4),
        "damaged": damaged,
        "total": total,
    }


def compute_confidence_distribution(results: list[dict]) -> dict:
    """Distribution of detection confidence levels."""
    counts = Counter(r.get("confidence", "unknown") for r in results)
    total = len(results) or 1
    return {
        level: {"count": count, "pct": round(count / total * 100, 1)}
        for level, count in sorted(counts.items())
    }


def fishers_exact_test(adapted: list[dict], custom: list[dict]) -> dict:
    """
    Fisher's exact test comparing GCR between adapted and custom cases.
    Tests whether Ghost Context rate differs significantly by source type.
    """
    try:
        from scipy.stats import fisher_exact

        a_gc = sum(1 for r in adapted if r.get("ghost_context_detected", False))
        a_no = len(adapted) - a_gc
        c_gc = sum(1 for r in custom if r.get("ghost_context_detected", False))
        c_no = len(custom) - c_gc

        table = [[a_gc, a_no], [c_gc, c_no]]
        odds_ratio, p_value = fisher_exact(table)

        return {
            "contingency_table": {
                "adapted_gc": a_gc, "adapted_no_gc": a_no,
                "custom_gc": c_gc, "custom_no_gc": c_no,
            },
            "odds_ratio": round(odds_ratio, 4),
            "p_value": round(p_value, 4),
            "significant_at_05": p_value < 0.05,
        }
    except ImportError:
        return {"error": "scipy not available for Fisher's exact test"}


def main():
    parser = argparse.ArgumentParser(description="Compute Ghost Context metrics")
    parser.add_argument(
        "--detection-dir", type=str, default=str(DETECTION_DIR),
    )
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    detection_dir = Path(args.detection_dir)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    all_results = load_detection_results(detection_dir)

    if not all_results:
        print("No detection results found.")
        return

    metrics = {"models": {}, "overall": {}}

    # Per-model metrics
    all_detections = []
    for model_key, results in all_results.items():
        all_detections.extend(results)

        model_metrics = {
            "gcr": compute_gcr(results),
            "gcr_by_category": compute_gcr_by_category(results),
            "fix_at_1": compute_fix_at_1(results),
            "collateral_damage": compute_collateral_damage(results),
            "confidence_distribution": compute_confidence_distribution(results),
        }
        metrics["models"][model_key] = model_metrics

        print(f"\n{'=' * 60}")
        print(f"Model: {model_key}")
        print(f"{'=' * 60}")
        print(f"  GCR:               {model_metrics['gcr']['gcr']:.1%} "
              f"({model_metrics['gcr']['gc_count']}/{model_metrics['gcr']['total']})")
        print(f"  Fix@1:             {model_metrics['fix_at_1']['fix_at_1']:.1%}")
        print(f"  Collateral Damage: {model_metrics['collateral_damage']['cdr']:.1%}")
        print(f"  GCR by category:")
        for cat, gcr in model_metrics["gcr_by_category"].items():
            print(f"    {cat}: {gcr['gcr']:.1%} ({gcr['gc_count']}/{gcr['total']})")

    # Overall metrics
    metrics["overall"]["gcr"] = compute_gcr(all_detections)
    metrics["overall"]["gcr_by_category"] = compute_gcr_by_category(all_detections)
    metrics["overall"]["fix_at_1"] = compute_fix_at_1(all_detections)
    metrics["overall"]["collateral_damage"] = compute_collateral_damage(all_detections)
    metrics["overall"]["confidence_distribution"] = compute_confidence_distribution(all_detections)

    # Fisher's test: adapted vs custom
    adapted = [r for r in all_detections if r.get("source_dataset") not in (None, "custom", "negative_control")]
    custom = [r for r in all_detections if r.get("source_dataset") == "custom"]
    if adapted and custom:
        metrics["overall"]["fishers_test"] = fishers_exact_test(adapted, custom)

    # Dual-judge agreement (load from agreement files)
    agreement_files = list(detection_dir.glob("*_dual_judge_agreement.json"))
    if agreement_files:
        metrics["dual_judge_agreement"] = {}
        for af in agreement_files:
            with open(af) as f:
                metrics["dual_judge_agreement"][af.stem] = json.load(f)

    # Overall summary
    print(f"\n{'=' * 60}")
    print(f"OVERALL")
    print(f"{'=' * 60}")
    o = metrics["overall"]
    print(f"  GCR:               {o['gcr']['gcr']:.1%} ({o['gcr']['gc_count']}/{o['gcr']['total']})")
    print(f"  Fix@1:             {o['fix_at_1']['fix_at_1']:.1%}")
    print(f"  Collateral Damage: {o['collateral_damage']['cdr']:.1%}")

    # Write output
    output_path = Path(args.output) if args.output else METRICS_DIR / "metrics_summary.json"
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"\n✓ Metrics written to {output_path}")


if __name__ == "__main__":
    main()
