from __future__ import annotations
"""
Unified AWS Bedrock inference client with:
- Multi-model format handling (Anthropic, Meta, DeepSeek)
- SHA-256 response caching to disk
- Exponential backoff with jitter for throttling
- Request/response audit logging
"""

import boto3
import json
import hashlib
import time
import os
import random
import logging
from typing import Optional
from pathlib import Path

from scripts.config import (
    AWS_REGION,
    BEDROCK_API_KEY,
    CACHE_DIR,
    get_model_family,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Bedrock client singleton
# ---------------------------------------------------------------------------
_client = None


def _get_client():
    """Lazily initialize the Bedrock runtime client."""
    global _client
    if _client is None:
        # Bedrock long-term API keys authenticate via bearer token.
        # boto3 checks for AWS_BEARER_TOKEN_BEDROCK in the environment
        # and uses it for authentication if present.
        if BEDROCK_API_KEY:
            os.environ["AWS_BEARER_TOKEN_BEDROCK"] = BEDROCK_API_KEY
        _client = boto3.client("bedrock-runtime", region_name=AWS_REGION)
    return _client


# ---------------------------------------------------------------------------
# Request body builders per model family
# ---------------------------------------------------------------------------

def _build_anthropic_body(
    system: Optional[str],
    user_message: str,
    max_tokens: int,
    temperature: float,
) -> dict:
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [{"role": "user", "content": user_message}],
    }
    if system:
        body["system"] = system
    return body


def _build_meta_body(
    system: Optional[str],
    user_message: str,
    max_tokens: int,
    temperature: float,
) -> dict:
    prompt = ""
    if system:
        prompt += (
            f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
            f"{system}<|eot_id|>"
        )
    prompt += (
        f"<|start_header_id|>user<|end_header_id|>\n"
        f"{user_message}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n"
    )
    return {
        "prompt": prompt,
        "max_gen_len": max_tokens,
        "temperature": temperature,
    }


def _build_deepseek_body(
    system: Optional[str],
    user_message: str,
    max_tokens: int,
    temperature: float,
) -> dict:
    """DeepSeek on Bedrock uses the OpenAI-compatible messages format."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user_message})
    return {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }


def _build_request_body(
    model_id: str,
    system: Optional[str],
    user_message: str,
    max_tokens: int,
    temperature: float,
) -> dict:
    family = get_model_family(model_id)
    if family == "anthropic":
        return _build_anthropic_body(system, user_message, max_tokens, temperature)
    elif family == "meta":
        return _build_meta_body(system, user_message, max_tokens, temperature)
    elif family == "deepseek":
        return _build_deepseek_body(system, user_message, max_tokens, temperature)
    else:
        raise ValueError(f"Unsupported model family '{family}' for model {model_id}")


# ---------------------------------------------------------------------------
# Response parsers per model family
# ---------------------------------------------------------------------------

def _parse_response(model_id: str, result: dict) -> str:
    family = get_model_family(model_id)
    if family == "anthropic":
        return result["content"][0]["text"]
    elif family == "meta":
        return result["generation"]
    elif family == "deepseek":
        return result["choices"][0]["message"]["content"]
    else:
        raise ValueError(f"Cannot parse response for family '{family}'")


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------

def _cache_key(model_id: str, system: Optional[str], user_message: str) -> str:
    raw = f"{model_id}|{system or ''}|{user_message}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def _cache_path(key: str) -> Path:
    return CACHE_DIR / f"{key}.json"


def _read_cache(key: str) -> Optional[str]:
    path = _cache_path(key)
    if path.exists():
        with open(path, "r") as f:
            data = json.load(f)
        return data.get("output")
    return None


def _write_cache(key: str, model_id: str, output: str):
    path = _cache_path(key)
    with open(path, "w") as f:
        json.dump({"model_id": model_id, "output": output}, f, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def invoke_bedrock(
    model_id: str,
    system: Optional[str],
    user_message: str,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    use_cache: bool = True,
    max_retries: int = 5,
) -> str:
    """
    Invoke a Bedrock model with unified format handling, caching, and retries.

    Args:
        model_id: Bedrock model identifier (e.g. 'anthropic.claude-sonnet-4-6')
        system: Optional system prompt
        user_message: User message / prompt content
        max_tokens: Maximum tokens in the response
        temperature: Sampling temperature (0.0 = deterministic)
        use_cache: Whether to use disk-based response caching
        max_retries: Maximum retry attempts on transient failures

    Returns:
        The model's text response, or "[INFERENCE_FAILED]" after exhausting retries.
    """
    # Check cache first
    if use_cache:
        key = _cache_key(model_id, system, user_message)
        cached = _read_cache(key)
        if cached is not None:
            logger.debug(f"Cache hit: {key} ({model_id})")
            return cached

    # Build request
    body = _build_request_body(model_id, system, user_message, max_tokens, temperature)
    client = _get_client()

    # Invoke with retries and exponential backoff with jitter
    for attempt in range(max_retries):
        try:
            response = client.invoke_model(
                modelId=model_id,
                body=json.dumps(body),
            )
            result = json.loads(response["body"].read())
            output = _parse_response(model_id, result)

            # Cache successful response
            if use_cache:
                _write_cache(key, model_id, output)

            return output

        except client.exceptions.ThrottlingException:
            wait = (2 ** attempt) * 3 + random.uniform(0, 2)
            logger.warning(
                f"Throttled on {model_id}, attempt {attempt + 1}/{max_retries}, "
                f"waiting {wait:.1f}s..."
            )
            time.sleep(wait)

        except Exception as e:
            wait = (2 ** attempt) * 2 + random.uniform(0, 1)
            logger.error(
                f"Error invoking {model_id}, attempt {attempt + 1}/{max_retries}: {e}"
            )
            time.sleep(wait)

    logger.error(f"All {max_retries} retries exhausted for {model_id}")
    return "[INFERENCE_FAILED]"


def cached_invoke(
    model_id: str,
    system: Optional[str],
    user_message: str,
    **kwargs,
) -> str:
    """Convenience alias — always uses cache."""
    return invoke_bedrock(model_id, system, user_message, use_cache=True, **kwargs)


# ---------------------------------------------------------------------------
# Batch helpers
# ---------------------------------------------------------------------------

def invoke_batch(
    model_id: str,
    prompts: list[dict],
    rate_limit_delay: float = 1.0,
    **kwargs,
) -> list[str]:
    """
    Invoke a model on a list of prompts with rate limiting.

    Each prompt dict should have: {"system": str|None, "user_message": str}

    Returns a list of responses in the same order as prompts.
    """
    results = []
    for i, prompt in enumerate(prompts):
        output = invoke_bedrock(
            model_id=model_id,
            system=prompt.get("system"),
            user_message=prompt["user_message"],
            **kwargs,
        )
        results.append(output)
        if i < len(prompts) - 1:
            time.sleep(rate_limit_delay)
    return results


# ---------------------------------------------------------------------------
# Utility: Parse JSON from LLM output
# ---------------------------------------------------------------------------

def parse_json_response(text: str) -> dict | list | None:
    """
    Attempt to parse JSON from an LLM response, handling common artifacts
    like markdown fences and preamble text.
    """
    import re

    cleaned = text.strip()

    # Try direct parse first
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Strip markdown code fences
    if cleaned.startswith("```"):
        # Remove opening fence (possibly with language tag)
        lines = cleaned.split("\n")
        start = 1
        end = len(lines)
        for i in range(1, len(lines)):
            if lines[i].strip() == "```":
                end = i
                break
        cleaned = "\n".join(lines[start:end]).strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

    # Try to find JSON object or array in the text
    for pattern in [r'\{[\s\S]*\}', r'\[[\s\S]*\]']:
        match = re.search(pattern, text)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                continue

    return None
