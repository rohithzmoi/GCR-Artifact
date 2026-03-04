"""
Unit tests for context_assembly.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.context_assembly import (
    assemble_context,
    assemble_masked_context,
    create_positional_variants,
    create_shuffled_variant,
    pad_context_to_length,
)
from scripts.config import MASK_TOKEN


SAMPLE_SPANS = [
    {
        "span_id": "s_rel_0",
        "content": "The current policy allows three days of remote work per week.",
        "label": "relevant",
        "source_description": "HR Policy v3.0",
        "word_count": 11,
    },
    {
        "span_id": "s_dist_0",
        "content": "The previous policy required all employees to work on-site five days a week with no exceptions.",
        "label": "distractor",
        "source_description": "HR Policy v1.0",
        "word_count": 17,
    },
    {
        "span_id": "s_fill_0",
        "content": "Company cafeteria menu is updated weekly.",
        "label": "filler",
        "source_description": "Employee Handbook",
        "word_count": 7,
    },
]


def test_assemble_context_contains_all_spans():
    """Assembled context should contain all span contents."""
    context = assemble_context(SAMPLE_SPANS)
    for span in SAMPLE_SPANS:
        assert span["content"] in context, f"Span {span['span_id']} not found in context"


def test_assemble_context_has_headers():
    """Each span should have a document header."""
    context = assemble_context(SAMPLE_SPANS)
    assert "[Document 1:" in context
    assert "[Document 2:" in context
    assert "[Document 3:" in context


def test_assemble_masked_context_masks_correct_span():
    """Masking should replace the target span with mask tokens."""
    context = assemble_masked_context(SAMPLE_SPANS, "s_dist_0")
    assert MASK_TOKEN in context
    assert "five days a week" not in context  # Distractor content removed


def test_assemble_masked_context_preserves_other_spans():
    """Non-masked spans should remain intact."""
    context = assemble_masked_context(SAMPLE_SPANS, "s_dist_0")
    assert "three days of remote work" in context  # Relevant preserved
    assert "cafeteria menu" in context  # Filler preserved


def test_create_positional_variants_count():
    """Should create exactly 3 variants: begin, middle, end."""
    case = {
        "case_id": "test_001",
        "spans": SAMPLE_SPANS,
        "query": "What is the remote work policy?",
        "gold_answer": "Three days per week",
        "category": "distractor_dominance",
    }
    variants = create_positional_variants(case)
    assert len(variants) == 3
    positions = {v["position_variant"] for v in variants}
    assert positions == {"beginning", "middle", "end"}


def test_create_positional_variants_preserves_all_spans():
    """All variants should contain all spans."""
    case = {
        "case_id": "test_001",
        "spans": SAMPLE_SPANS,
        "query": "test?",
        "gold_answer": "test",
        "category": "distractor_dominance",
    }
    variants = create_positional_variants(case)
    for variant in variants:
        span_ids = {s["span_id"] for s in variant["spans"]}
        expected_ids = {s["span_id"] for s in SAMPLE_SPANS}
        assert span_ids == expected_ids, (
            f"Variant {variant['position_variant']} missing spans: "
            f"{expected_ids - span_ids}"
        )


def test_create_positional_variants_relevant_position():
    """Relevant span should be at the expected position."""
    case = {
        "case_id": "test_001",
        "spans": SAMPLE_SPANS,
        "query": "test?",
        "gold_answer": "test",
        "category": "distractor_dominance",
    }
    variants = create_positional_variants(case)

    for v in variants:
        relevant_indices = [
            i for i, s in enumerate(v["spans"]) if s["label"] == "relevant"
        ]
        if v["position_variant"] == "beginning":
            assert relevant_indices[0] == 0
        elif v["position_variant"] == "end":
            assert relevant_indices[-1] == len(v["spans"]) - 1


def test_create_shuffled_variant():
    """Shuffled variant should have the same spans but potentially different order."""
    case = {
        "case_id": "test_001",
        "spans": SAMPLE_SPANS,
        "query": "test?",
        "gold_answer": "test",
        "category": "distractor_dominance",
    }
    variant = create_shuffled_variant(case, seed=42)
    assert variant["position_variant"] == "shuffled"
    assert variant["case_id"] == "test_001_shuffled"
    span_ids = {s["span_id"] for s in variant["spans"]}
    assert span_ids == {s["span_id"] for s in SAMPLE_SPANS}


def test_pad_context_to_length():
    """Padded context should have approximately the target token count."""
    padded = pad_context_to_length(SAMPLE_SPANS, target_tokens=2000)
    total_words = sum(len(s["content"].split()) for s in padded)
    # 2000 tokens ≈ ~1500 words (rough estimate)
    assert total_words > 500, f"Only {total_words} words — padding insufficient"
    assert len(padded) > len(SAMPLE_SPANS), "No filler spans added"


def test_pad_context_preserves_originals():
    """Original spans should be unchanged after padding."""
    padded = pad_context_to_length(SAMPLE_SPANS, target_tokens=2000)
    original_ids = {s["span_id"] for s in SAMPLE_SPANS}
    padded_ids = {s["span_id"] for s in padded}
    assert original_ids.issubset(padded_ids), "Original spans missing"


def test_masked_context_different_from_baseline():
    """Masked context should differ from baseline (regression check)."""
    baseline = assemble_context(SAMPLE_SPANS)
    masked = assemble_masked_context(SAMPLE_SPANS, "s_dist_0")
    assert baseline != masked
