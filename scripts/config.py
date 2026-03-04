"""
Centralized configuration for the Ghost Context experiment.
Loads settings from .env and provides model registry, paths, and constants.
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

CORPUS_DIR = PROJECT_ROOT / "corpus"
CORPUS_RAW_DIR = CORPUS_DIR / "raw"
CORPUS_ADAPTED_DIR = CORPUS_DIR / "adapted"
CORPUS_CUSTOM_DIR = CORPUS_DIR / "custom"
CORPUS_ENRICHED_DIR = CORPUS_DIR / "enriched"
CORPUS_FINAL = CORPUS_DIR / "full_corpus.jsonl"

RESULTS_DIR = PROJECT_ROOT / "results"
CACHE_DIR = RESULTS_DIR / "cache"
BASELINE_DIR = RESULTS_DIR / "baseline"
CLAIMS_DIR = RESULTS_DIR / "claims"
MASKED_DIR = RESULTS_DIR / "masked"
DETECTION_DIR = RESULTS_DIR / "detection"
METRICS_DIR = RESULTS_DIR / "metrics"

VALIDATION_DIR = PROJECT_ROOT / "validation"

# Ensure directories exist
for d in [
    CORPUS_RAW_DIR, CORPUS_ADAPTED_DIR, CORPUS_CUSTOM_DIR, CORPUS_ENRICHED_DIR,
    CACHE_DIR, BASELINE_DIR, CLAIMS_DIR, MASKED_DIR, DETECTION_DIR, METRICS_DIR,
    VALIDATION_DIR, VALIDATION_DIR / "ablations",
]:
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# AWS / Bedrock
# ---------------------------------------------------------------------------
AWS_REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
BEDROCK_API_KEY = os.getenv("BEDROCK_API_KEY", "")

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))

# ---------------------------------------------------------------------------
# Model Registry
# ---------------------------------------------------------------------------
# Role: "judge" = evaluation only, "test" = subject of Ghost Context evaluation

MODEL_REGISTRY = {
    # ── Judge Model (never a test subject) ──
    "claude-sonnet-4.6": {
        "model_id": "us.anthropic.claude-sonnet-4-6",
        "role": "judge",
        "family": "anthropic",
        "max_context_tokens": 200_000,
        "max_output_tokens": 8192,
        "description": "Primary judge — claim extraction, detection, corpus validation",
    },
    # ── Test Models ──
    "claude-haiku-4.5": {
        "model_id": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
        "role": "test",
        "family": "anthropic",
        "max_context_tokens": 200_000,
        "max_output_tokens": 8192,
        "description": "Smaller Anthropic model",
    },
    "deepseek-v3.2": {
        "model_id": "deepseek.v3.2",
        "role": "test",
        "family": "deepseek",
        "max_context_tokens": 128_000,
        "max_output_tokens": 8192,
        "description": "Non-Anthropic comparison",
    },
    "llama-3.3-70b": {
        "model_id": "us.meta.llama3-3-70b-instruct-v1:0",
        "role": "test",
        "family": "meta",
        "max_context_tokens": 128_000,
        "max_output_tokens": 4096,
        "description": "Open-weight comparison",
    },
}

# Convenience accessors
JUDGE_MODEL_KEY = "claude-sonnet-4.6"
JUDGE_MODEL_ID = MODEL_REGISTRY[JUDGE_MODEL_KEY]["model_id"]

TEST_MODEL_KEYS = [k for k, v in MODEL_REGISTRY.items() if v["role"] == "test"]
TEST_MODEL_IDS = [MODEL_REGISTRY[k]["model_id"] for k in TEST_MODEL_KEYS]

ALL_MODEL_KEYS = list(MODEL_REGISTRY.keys())
ALL_MODEL_IDS = [MODEL_REGISTRY[k]["model_id"] for k in ALL_MODEL_KEYS]


def get_model_info(model_id_or_key: str) -> dict:
    """Look up model info by model_id or short key."""
    if model_id_or_key in MODEL_REGISTRY:
        return MODEL_REGISTRY[model_id_or_key]
    for info in MODEL_REGISTRY.values():
        if info["model_id"] == model_id_or_key:
            return info
    raise ValueError(f"Unknown model: {model_id_or_key}")


def get_model_family(model_id: str) -> str:
    """Return the family string (anthropic, deepseek, meta) for a model_id."""
    try:
        return get_model_info(model_id)["family"]
    except ValueError:
        # Infer from model_id prefix (handles us.anthropic.*, etc.)
        mid = model_id.lower()
        if "anthropic" in mid:
            return "anthropic"
        elif "meta" in mid or "llama" in mid:
            return "meta"
        elif "deepseek" in mid:
            return "deepseek"
        raise ValueError(f"Cannot determine family for model: {model_id}")


def get_short_name(model_id: str) -> str:
    """Return a short human-readable name for a model_id (for file names)."""
    for key, info in MODEL_REGISTRY.items():
        if info["model_id"] == model_id:
            return key
    return model_id.replace(".", "_").replace(":", "_")


# ---------------------------------------------------------------------------
# Experiment Constants
# ---------------------------------------------------------------------------
SPAN_SEPARATOR = "\n\n---\n\n"
MASK_TOKEN = "[MASKED CONTENT]"
TEMPERATURE_BASELINE = 0.0       # Deterministic for reproducibility
TEMPERATURE_GENERATION = 0.7     # Higher for corpus case generation
TEMPERATURE_PASSAGES = 0.3       # Low for realistic passage generation

# Dual-judge enhancement
DUAL_JUDGE_SAMPLE_FRACTION = 0.30
DUAL_JUDGE_SECONDARY_KEY = "deepseek-v3.2"     # Fallback: "llama-3.3-70b"
DUAL_JUDGE_SECONDARY_ID = MODEL_REGISTRY[DUAL_JUDGE_SECONDARY_KEY]["model_id"]

# Determinism validation enhancement
DETERMINISM_SAMPLE_FRACTION = 0.10
DETERMINISM_REPETITIONS = 3

# Ghost Context categories
GC_CATEGORIES = [
    "temporal_bleed",
    "cross_document_fusion",
    "distractor_dominance",
    "instruction_data",
]

NEGATIVE_CONTROL_CATEGORY = "negative_control"

# Positional variants
POSITION_VARIANTS = ["beginning", "middle", "end"]

# Scaling experiment context lengths (approximate token counts)
SCALING_CONTEXT_LENGTHS = [2000, 8000, 32000]
SCALING_SUBSET_SIZE = 15
