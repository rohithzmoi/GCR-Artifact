from __future__ import annotations
"""
Context assembly utilities for the Ghost Context experiment.
Handles context construction, span masking, positional variants, and context padding.
"""

import random
from typing import Optional

from scripts.config import SPAN_SEPARATOR, MASK_TOKEN, POSITION_VARIANTS


def assemble_context(spans: list[dict], order: str = "as_given") -> str:
    """
    Assemble spans into a single context string with document headers.

    Args:
        spans: List of span dicts with 'content' and 'source_description'
        order: "as_given" or "shuffled"
    """
    if order == "shuffled":
        spans = random.sample(spans, len(spans))

    parts = []
    for i, span in enumerate(spans):
        header = f"[Document {i + 1}: {span['source_description']}]"
        parts.append(f"{header}\n{span['content']}")

    return SPAN_SEPARATOR.join(parts)


def assemble_masked_context(spans: list[dict], mask_span_id: str) -> str:
    """
    Replace a specific span with mask tokens, preserving approximate length.

    Args:
        spans: List of span dicts
        mask_span_id: span_id of the span to mask
    """
    parts = []
    for i, span in enumerate(spans):
        header = f"[Document {i + 1}: {span['source_description']}]"
        if span["span_id"] == mask_span_id:
            word_count = len(span["content"].split())
            mask_content = " ".join([MASK_TOKEN] * max(1, word_count // 2))
            parts.append(f"{header}\n{mask_content}")
        else:
            parts.append(f"{header}\n{span['content']}")

    return SPAN_SEPARATOR.join(parts)


def create_positional_variants(case: dict) -> list[dict]:
    """
    Create 3 variants: relevant span at beginning, middle, end.
    Returns list of modified case dicts with 'position_variant' field.
    """
    import copy

    relevant = [s for s in case["spans"] if s["label"] == "relevant"]
    others = [s for s in case["spans"] if s["label"] != "relevant"]

    variants = []

    # Beginning
    variant_begin = copy.deepcopy(case)
    variant_begin["case_id"] = f"{case['case_id']}_pos_begin"
    variant_begin["spans"] = relevant + others
    variant_begin["position_variant"] = "beginning"
    variants.append(variant_begin)

    # Middle
    variant_mid = copy.deepcopy(case)
    mid = len(others) // 2
    reordered = others[:mid] + relevant + others[mid:]
    variant_mid["case_id"] = f"{case['case_id']}_pos_middle"
    variant_mid["spans"] = reordered
    variant_mid["position_variant"] = "middle"
    variants.append(variant_mid)

    # End
    variant_end = copy.deepcopy(case)
    variant_end["case_id"] = f"{case['case_id']}_pos_end"
    variant_end["spans"] = others + relevant
    variant_end["position_variant"] = "end"
    variants.append(variant_end)

    return variants


def create_shuffled_variant(case: dict, seed: Optional[int] = None) -> dict:
    """
    Create a single shuffled-order variant of a case.
    Enhancement: span-order randomization for all categories.
    """
    import copy

    variant = copy.deepcopy(case)
    variant["case_id"] = f"{case['case_id']}_shuffled"
    variant["position_variant"] = "shuffled"

    rng = random.Random(seed)
    variant["spans"] = rng.sample(variant["spans"], len(variant["spans"]))

    return variant


def pad_context_to_length(spans: list[dict], target_tokens: int) -> list[dict]:
    """
    Add neutral filler spans to reach approximate target token count.
    Used for the scaling experiment (GCR vs. context length).
    """
    import copy

    FILLER_PARAGRAPHS = [
        "The quarterly review process involves multiple stakeholders from across departments who contribute to the assessment of ongoing initiatives and operational efficiency metrics. Regular reporting cycles ensure that all performance indicators are tracked against established baselines.",
        "Standard operating procedures require comprehensive documentation of all process changes, including revision history, approval chains, and implementation timelines. Each procedural update undergoes a multi-stage review before becoming effective.",
        "Environmental compliance reporting follows a structured format that includes baseline measurements, periodic assessments, and corrective action documentation. All reports are archived according to regulatory retention requirements.",
        "The vendor evaluation framework considers multiple factors including service level agreement compliance, cost benchmarking against industry standards, and strategic alignment with organizational goals. Annual reviews determine contract renewal decisions.",
        "Quality assurance protocols mandate systematic testing at each stage of the development lifecycle. Test results are documented in standardized formats and reviewed by designated quality officers before sign-off.",
        "Training and development programs are structured around competency frameworks that align individual growth plans with organizational capability requirements. Participation metrics are tracked and reported quarterly.",
    ]

    # Estimate current token count (rough: 1 word ≈ 1.3 tokens)
    current_tokens = sum(len(s["content"].split()) * 1.3 for s in spans)

    padded = copy.deepcopy(spans)
    filler_idx = 0

    while current_tokens < target_tokens and filler_idx < 200:
        filler_text = FILLER_PARAGRAPHS[filler_idx % len(FILLER_PARAGRAPHS)]
        # Repeat to get longer filler
        repeated = " ".join([filler_text] * 3)
        padded.append({
            "span_id": f"filler_pad_{filler_idx}",
            "content": repeated,
            "label": "filler",
            "source_description": f"Background Document {filler_idx + 1}",
            "word_count": len(repeated.split()),
        })
        current_tokens += len(repeated.split()) * 1.3
        filler_idx += 1

    return padded
