#!/bin/bash
# ============================================================================
# Ghost Context — Extended Test Suite Pipeline
#
# Runs Suites A, B, and E through the full pipeline.
# Suite E re-scores existing results (no new inference needed).
# Suites A and B generate new cases, then run baseline → mask → detect.
#
# Usage:
#   chmod +x run_extended.sh
#   ./run_extended.sh                # Run all extended suites
#   ./run_extended.sh --suite-e      # Only Suite E (re-scoring)
#   ./run_extended.sh --suite-a      # Only Suite A (same-topic)
#   ./run_extended.sh --suite-b      # Only Suite B (near-dup)
#   ./run_extended.sh --generate     # Only generate A+B cases (no pipeline)
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Activate virtual environment
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
fi

# Parse args
RUN_E=""
RUN_A=""
RUN_B=""
GENERATE_ONLY=""
RUN_ALL="true"

for arg in "$@"; do
    case $arg in
        --suite-e) RUN_E="true"; RUN_ALL="" ;;
        --suite-a) RUN_A="true"; RUN_ALL="" ;;
        --suite-b) RUN_B="true"; RUN_ALL="" ;;
        --generate) GENERATE_ONLY="true"; RUN_ALL="" ;;
    esac
done

echo "=================================================="
echo " Ghost Context — Extended Test Suites"
echo "=================================================="

# ── Suite E: Open-ended re-scoring ─────────────────────────────────────────
if [ -n "$RUN_ALL" ] || [ -n "$RUN_E" ]; then
    echo ""
    echo "Suite E: Open-ended Detection (re-scoring existing results)"
    echo "--------------------------------------------------"
    python3 scripts/detect_open_ended.py --models all
    echo "  ✓ Suite E complete"
fi

# ── Suite A: Same-topic conflicting facts ──────────────────────────────────
if [ -n "$RUN_ALL" ] || [ -n "$RUN_A" ] || [ -n "$GENERATE_ONLY" ]; then
    echo ""
    echo "Suite A: Same-Topic Conflicting Facts"
    echo "--------------------------------------------------"
    echo "  → Generating cases..."
    python3 scripts/generate_same_topic_cases.py --count 60
fi

if ([ -n "$RUN_ALL" ] || [ -n "$RUN_A" ]) && [ -z "$GENERATE_ONLY" ]; then
    echo "  → Running baseline (3 models)..."
    python3 scripts/run_baseline.py --models all --corpus corpus/custom/suite_a_same_topic.jsonl --output-suffix _suite_a
    echo "  → Running mask-and-rerun (3 models)..."
    python3 scripts/run_mask_rerun.py --models all --baseline-suffix _suite_a --output-suffix _suite_a
    echo "  → Running detection (3 models)..."
    python3 scripts/detect_ghost_context.py --models all --masked-suffix _suite_a --output-suffix _suite_a
    echo "  ✓ Suite A complete"
fi

# ── Suite B: Near-duplicate documents ──────────────────────────────────────
if [ -n "$RUN_ALL" ] || [ -n "$RUN_B" ] || [ -n "$GENERATE_ONLY" ]; then
    echo ""
    echo "Suite B: Near-Duplicate Documents"
    echo "--------------------------------------------------"
    echo "  → Generating cases..."
    python3 scripts/generate_near_duplicates.py --count 40
fi

if ([ -n "$RUN_ALL" ] || [ -n "$RUN_B" ]) && [ -z "$GENERATE_ONLY" ]; then
    echo "  → Running baseline (3 models)..."
    python3 scripts/run_baseline.py --models all --corpus corpus/custom/suite_b_near_duplicates.jsonl --output-suffix _suite_b
    echo "  → Running mask-and-rerun (3 models)..."
    python3 scripts/run_mask_rerun.py --models all --baseline-suffix _suite_b --output-suffix _suite_b
    echo "  → Running detection (3 models)..."
    python3 scripts/detect_ghost_context.py --models all --masked-suffix _suite_b --output-suffix _suite_b
    echo "  ✓ Suite B complete"
fi

# ── Done ──────────────────────────────────────────────────────────────────
echo ""
echo "=================================================="
echo " Extended Suites Complete!"
echo "=================================================="
echo " Suite E:  results/open_ended_detection/"
echo " Suite A:  results/detection/*_suite_a.jsonl"
echo " Suite B:  results/detection/*_suite_b.jsonl"
echo "=================================================="
