from __future__ import annotations
#!/usr/bin/env python3
"""
Generate publication-ready tables from metrics.

Outputs LaTeX and Markdown formats for:
- Table 1: Overall GCR by Model
- Table 2: GCR by Category × Model
- Table 3: Positional variant results

Usage:
    python scripts/generate_tables.py [--metrics results/metrics/metrics_summary.json]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.config import METRICS_DIR, RESULTS_DIR


def gen_table1_overall(metrics: dict) -> tuple[str, str]:
    """Table 1: Overall Ghost Context Rate by Model."""
    models = metrics.get("models", {})

    # Markdown
    md = "| Model | GCR | Fix@1 | Collateral Damage | n |\n"
    md += "|-------|-----|-------|-------------------|---|\n"

    # LaTeX
    latex = "\\begin{table}[h]\n\\centering\n\\caption{Ghost Context Rate by Model}\n"
    latex += "\\begin{tabular}{lcccc}\n\\toprule\n"
    latex += "Model & GCR & Fix@1 & Coll. Dmg. & $n$ \\\\\n\\midrule\n"

    for model_key, m in sorted(models.items()):
        gcr = m["gcr"]["gcr"]
        fix = m["fix_at_1"]["fix_at_1"]
        cdr = m["collateral_damage"]["cdr"]
        n = m["gcr"]["total"]

        md += f"| {model_key} | {gcr:.1%} | {fix:.1%} | {cdr:.1%} | {n} |\n"
        latex += f"{model_key} & {gcr:.1%} & {fix:.1%} & {cdr:.1%} & {n} \\\\\n"

    # Overall
    o = metrics["overall"]
    md += f"| **Overall** | **{o['gcr']['gcr']:.1%}** | **{o['fix_at_1']['fix_at_1']:.1%}** | **{o['collateral_damage']['cdr']:.1%}** | **{o['gcr']['total']}** |\n"
    latex += "\\midrule\n"
    latex += f"Overall & {o['gcr']['gcr']:.1%} & {o['fix_at_1']['fix_at_1']:.1%} & {o['collateral_damage']['cdr']:.1%} & {o['gcr']['total']} \\\\\n"
    latex += "\\bottomrule\n\\end{tabular}\n\\label{tab:gcr-model}\n\\end{table}\n"

    return md, latex


def gen_table2_category(metrics: dict) -> tuple[str, str]:
    """Table 2: GCR by Category × Model."""
    models = metrics.get("models", {})
    categories = set()
    for m in models.values():
        categories.update(m.get("gcr_by_category", {}).keys())
    categories = sorted(categories)

    model_keys = sorted(models.keys())

    # Markdown
    header = "| Category | " + " | ".join(model_keys) + " |\n"
    sep = "|----------|" + "|".join(["-----"] * len(model_keys)) + "|\n"
    md = header + sep

    # LaTeX
    cols = "l" + "c" * len(model_keys)
    latex = "\\begin{table}[h]\n\\centering\n\\caption{GCR by Category and Model}\n"
    latex += f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n"
    latex += "Category & " + " & ".join(model_keys) + " \\\\\n\\midrule\n"

    for cat in categories:
        row_md = f"| {cat} |"
        row_latex = f"{cat}"
        for mk in model_keys:
            cat_gcr = models[mk].get("gcr_by_category", {}).get(cat, {})
            gcr = cat_gcr.get("gcr", 0)
            n = cat_gcr.get("total", 0)
            row_md += f" {gcr:.0%} ({n}) |"
            row_latex += f" & {gcr:.0%} ({n})"
        md += row_md + "\n"
        latex += row_latex + " \\\\\n"

    latex += "\\bottomrule\n\\end{tabular}\n\\label{tab:gcr-category}\n\\end{table}\n"

    return md, latex


def gen_table3_agreement(metrics: dict) -> tuple[str, str]:
    """Table 3: Dual-judge inter-judge agreement."""
    agreement = metrics.get("dual_judge_agreement", {})

    if not agreement:
        return "No dual-judge data available.\n", ""

    md = "| Model | Primary Judge | Secondary Judge | Sample | Agreement | Cohen's κ |\n"
    md += "|-------|--------------|-----------------|--------|-----------|----------|\n"

    latex = "\\begin{table}[h]\n\\centering\n\\caption{Inter-Judge Agreement}\n"
    latex += "\\begin{tabular}{lccccc}\n\\toprule\n"
    latex += "Model & Primary & Secondary & $n$ & Agreement & $\\kappa$ \\\\\n\\midrule\n"

    for key, data in sorted(agreement.items()):
        model = key.replace("_dual_judge_agreement", "")
        pj = data.get("primary_judge", "")
        sj = data.get("secondary_judge", "")
        n = data.get("sample_size", 0)
        agree = data.get("raw_agreement_pct", 0)
        kappa = data.get("cohens_kappa", 0)

        md += f"| {model} | {pj} | {sj} | {n} | {agree:.1f}% | {kappa:.3f} |\n"
        latex += f"{model} & {pj} & {sj} & {n} & {agree:.1f}\\% & {kappa:.3f} \\\\\n"

    latex += "\\bottomrule\n\\end{tabular}\n\\label{tab:agreement}\n\\end{table}\n"

    return md, latex


def main():
    parser = argparse.ArgumentParser(description="Generate publication tables")
    parser.add_argument(
        "--metrics", type=str,
        default=str(METRICS_DIR / "metrics_summary.json"),
    )
    parser.add_argument("--output-dir", type=str, default=str(METRICS_DIR))
    args = parser.parse_args()

    with open(args.metrics) as f:
        metrics = json.load(f)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate tables
    generators = [
        ("table1_gcr_by_model", gen_table1_overall),
        ("table2_gcr_by_category", gen_table2_category),
        ("table3_agreement", gen_table3_agreement),
    ]

    for name, gen_fn in generators:
        md, latex = gen_fn(metrics)

        # Write Markdown
        md_path = output_dir / f"{name}.md"
        with open(md_path, "w") as f:
            f.write(md)

        # Write LaTeX
        if latex:
            tex_path = output_dir / f"{name}.tex"
            with open(tex_path, "w") as f:
                f.write(latex)

        print(f"✓ {name}: {md_path}")

    print(f"\nAll tables generated in {output_dir}")


if __name__ == "__main__":
    main()
