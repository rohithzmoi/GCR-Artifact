# Ghost Context: Measuring Cross-Context Interference in Long-Context Language Models

**Anonymous Artifact** — Submitted for blind review.

This repository contains the complete experiment pipeline, evaluation corpus, and results for measuring Ghost Context rates across multiple LLMs using a hybrid evaluation corpus and the mask-and-rerun detection protocol.

## Overview

Ghost Context is a phenomenon where irrelevant spans in a long-context prompt silently shape model outputs, producing errors that are neither fabrication nor omission but *misattributed grounding*: a claim supported by the wrong part of the input. This artifact provides:

- A **272-case evaluation corpus** spanning four Ghost Context categories
- A **mask-and-rerun causal attribution pipeline** with dual-judge calibration
- **Pre-computed results** for three models (Claude Haiku 4.5, DeepSeek V3.2, Llama 3.3 70B)
- **Positional variant** and **context scaling** experiments
- The **full paper** in ACL format

## Quick Start

```bash
# 1. Setup
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Configure credentials
cp .env.example .env
# Edit .env with your AWS Bedrock credentials

# 3. Run the full pipeline
chmod +x run_all.sh
./run_all.sh

# 4. Or run a smoke test (5 cases, 1 model)
./run_all.sh --smoke
```

## Pipeline Phases

| Phase | Script | Description |
|-------|--------|-------------|
| 0 | `scripts/adapt_*.py`, `scripts/generate_custom_cases.py`, `scripts/assemble_corpus.py` | Corpus construction |
| 1 | `scripts/run_baseline.py` | Baseline generation |
| 2 | `scripts/extract_claims.py` | Claim extraction |
| 3 | `scripts/run_mask_rerun.py` | Mask-and-rerun |
| 4 | `scripts/detect_ghost_context.py` | Ghost Context detection |
| — | `scripts/compute_metrics.py` | Compute GCR, Fix@1, collateral damage |
| — | `scripts/generate_tables.py` | Generate LaTeX/Markdown tables |

## Directory Structure

```
├── scripts/              # All pipeline scripts (24 files)
├── tests/                # Unit tests
├── corpus/               # Evaluation corpus
│   ├── adapted/          # Adapted benchmark cases (MuSiQue, HotpotQA, SituatedQA)
│   ├── custom/           # LLM-generated custom cases
│   ├── enriched/         # After annotation enrichment
│   ├── full_corpus.jsonl # Final assembled corpus (272 cases)
│   └── *.jsonl           # Per-category corpus files
├── results/              # Pre-computed experiment outputs
│   ├── baseline/         # Phase 1 outputs
│   ├── claims/           # Phase 2 extracted claims
│   ├── masked/           # Phase 3 masked rerun outputs
│   ├── detection/        # Phase 4 detection judgments + dual-judge agreement
│   ├── metrics/          # Final computed metrics and tables
│   ├── open_ended_detection/  # Open-ended influence detection
│   └── scaling/          # Context scaling experiment results
├── paper/                # Paper source (ACL format, anonymous)
├── requirements.txt      # Python dependencies
├── .env.example          # Credential template
├── run_all.sh            # Full pipeline orchestrator
└── run_extended.sh       # Extended test suites (Suite A, B, E)
```

## Models

| Role | Model | Bedrock Model ID |
|------|-------|-----------------|
| Judge | Claude Sonnet 4.6 | `us.anthropic.claude-sonnet-4-6` |
| Test | Claude Haiku 4.5 | `us.anthropic.claude-haiku-4-5-20251001-v1:0` |
| Test | DeepSeek V3.2 | `deepseek.v3.2` |
| Test | Llama 3.3 70B Instruct | `us.meta.llama3-3-70b-instruct-v1:0` |

> The judge model (Sonnet 4.6) is used exclusively for evaluation (claim extraction, ghost context detection, corpus validation). It is never tested as a subject to avoid circularity.

## Reproducibility

- Every API response can be cached to `results/cache/` (SHA-256 keyed)
- Random seed is fixed at 42 (configurable via `.env`)
- All scripts support `--resume` to continue from checkpoints
- Pre-computed results are included so the paper can be verified without API access

## Pre-computed Results

The `results/` directory contains all outputs from our experiments. Key files:

- `results/metrics/metrics_summary.json` — Aggregate metrics (GCR, Fix@1, collateral damage)
- `results/metrics/table1_gcr_by_model.tex` — Table 1: GCR by model
- `results/metrics/table2_gcr_by_category.tex` — Table 2: GCR by category
- `results/metrics/table3_agreement.tex` — Table 3: Dual-judge agreement
- `results/detection/*_dual_judge_agreement.json` — Per-model agreement statistics

## License

This project is licensed under the Apache License 2.0 — see [LICENSE](LICENSE) for details.

## Citation

```bibtex
@article{ghostcontext2026,
  title={Ghost Context: Measuring Cross-Context Interference in Long-Context Language Models},
  author={Anonymous},
  year={2026}
}
```
