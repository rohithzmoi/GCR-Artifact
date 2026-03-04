#!/bin/bash
# ============================================================================
# Ghost Context Experiment — Full Pipeline Orchestrator
#
# Runs all phases end-to-end with checkpointing.
# Each phase checks for existing outputs and skips completed work.
#
# Usage:
#   chmod +x run_all.sh
#   ./run_all.sh [--smoke]          # Smoke test: 5 cases, 1 model
#   ./run_all.sh                    # Full experiment
#   ./run_all.sh --skip-corpus      # Skip corpus construction (use existing)
#   ./run_all.sh --dual-judge       # Enable dual-judge enhancement
# ============================================================================

set -e  # Exit on first error

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Activate virtual environment
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
fi

# Parse args
SMOKE=""
SKIP_CORPUS=""
DUAL_JUDGE=""
MODELS_FLAG="--models all"

for arg in "$@"; do
    case $arg in
        --smoke) SMOKE="--smoke"; MODELS_FLAG="--model claude-haiku-4.5" ;;
        --skip-corpus) SKIP_CORPUS="true" ;;
        --dual-judge) DUAL_JUDGE="--dual-judge" ;;
    esac
done

echo "=================================================="
echo " Ghost Context Experiment Pipeline"
echo "=================================================="
echo " Smoke test:   ${SMOKE:-no}"
echo " Skip corpus:  ${SKIP_CORPUS:-no}"
echo " Dual judge:   ${DUAL_JUDGE:-no}"
echo "=================================================="

# ── Phase 0: Corpus Construction ──────────────────────────────────────────
if [ -z "$SKIP_CORPUS" ] && [ -z "$SMOKE" ]; then
    echo ""
    echo "Phase 0: Corpus Construction"
    echo "--------------------------------------------------"

    echo "  → Adapting MuSiQue..."
    python3 scripts/adapt_musique.py

    echo "  → Adapting HotpotQA..."
    python3 scripts/adapt_hotpotqa.py

    echo "  → Adapting SituatedQA..."
    python3 scripts/adapt_situatedqa.py

    echo "  → Generating custom cases..."
    python3 scripts/generate_custom_cases.py

    echo "  → Enriching annotations..."
    python3 scripts/enrich_annotations.py

    echo "  → Assembling corpus..."
    python3 scripts/assemble_corpus.py --skip-llm-validation

    echo "  ✓ Corpus construction complete"
fi

# ── Phase 1: Baseline Generation ──────────────────────────────────────────
echo ""
echo "Phase 1: Baseline Generation"
echo "--------------------------------------------------"
if [ -n "$SMOKE" ]; then
    python3 scripts/run_baseline.py --smoke
else
    python3 scripts/run_baseline.py $MODELS_FLAG
fi

# ── Phase 2: Claim Extraction ─────────────────────────────────────────────
echo ""
echo "Phase 2: Claim Extraction"
echo "--------------------------------------------------"
python3 scripts/extract_claims.py

# ── Phase 3: Mask-and-Rerun ───────────────────────────────────────────────
echo ""
echo "Phase 3: Mask-and-Rerun"
echo "--------------------------------------------------"
if [ -n "$SMOKE" ]; then
    python3 scripts/run_mask_rerun.py --model claude-haiku-4.5
else
    python3 scripts/run_mask_rerun.py $MODELS_FLAG
fi

# ── Phase 4: Ghost Context Detection ─────────────────────────────────────
echo ""
echo "Phase 4: Ghost Context Detection"
echo "--------------------------------------------------"
if [ -n "$SMOKE" ]; then
    python3 scripts/detect_ghost_context.py --model claude-haiku-4.5 $DUAL_JUDGE
else
    python3 scripts/detect_ghost_context.py $MODELS_FLAG $DUAL_JUDGE
fi

# ── Positional Variants (skip in smoke mode) ──────────────────────────────
if [ -z "$SMOKE" ]; then
    echo ""
    echo "Positional Variant Experiments"
    echo "--------------------------------------------------"
    python3 scripts/run_positional_variants.py $MODELS_FLAG

    echo "  → Running variant mask-and-rerun (3 models)..."
    python3 scripts/run_mask_rerun.py $MODELS_FLAG \
        --corpus corpus/variant_corpus.jsonl \
        --baseline-suffix _variants \
        --output-suffix _variants

    echo "  → Running variant detection (3 models)..."
    python3 scripts/detect_ghost_context.py $MODELS_FLAG \
        --masked-suffix _variants \
        --output-suffix _variants
fi

# ── Scaling Experiment (skip in smoke mode) ───────────────────────────────
if [ -z "$SMOKE" ]; then
    echo ""
    echo "Context Scaling Experiment"
    echo "--------------------------------------------------"
    python3 scripts/run_scaling_experiment.py $MODELS_FLAG
fi

# ── Metrics & Tables ─────────────────────────────────────────────────────
echo ""
echo "Computing Metrics"
echo "--------------------------------------------------"
python3 scripts/compute_metrics.py

echo ""
echo "Generating Tables"
echo "--------------------------------------------------"
python3 scripts/generate_tables.py

# ── Done ──────────────────────────────────────────────────────────────────
echo ""
echo "=================================================="
echo " Pipeline Complete!"
echo "=================================================="
echo " Results:  results/"
echo " Metrics:  results/metrics/metrics_summary.json"
echo " Tables:   results/metrics/table*.md"
echo "=================================================="
