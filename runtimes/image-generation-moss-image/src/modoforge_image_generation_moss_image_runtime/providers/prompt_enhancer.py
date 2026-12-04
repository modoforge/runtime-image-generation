"""Prompt enhancement with the text encoder's own Qwen3.5-9B weights run as an instruct model.

MOSS-Image has no separately trained enhancer; the official recipe is an agent skill that
rewrites an idea into the dense caption the model was trained on. This module carries that
guidance as a system prompt for the text encoder's full checkpoint (every text encoder
component ships ``lm_head``) and parses the reply back into a plain caption.
"""

from __future__ import annotations

import re

from modoforge_image_generation_moss_image_runtime.errors import ProviderExecutionError

SYSTEM_PROMPT = """You expand image-generation requests into detailed captions for the MOSS-Image text-to-image model.

Preserve the user's subjects, counts, relationships, medium, style, exclusions and any visible wording. Describe visible choices: subject and action, relevant appearance, setting, camera and framing, medium, lighting, materials, palette and mood. Express spatial relations in words. Keep an explicitly minimalist brief minimalist; develop a rich brief without turning it into a generic template.

Write descriptive prose in English unless the request asks for another language. Quote visible text verbatim in its original language, keeping punctuation, capitalization and requested line breaks. A quoted sentence in the request is not necessarily text to render; distinguish visible wording from instructions. Never invent names, watermarks or copy the user did not ask for.

Do not add quality tags, style changes the user did not request, word budgets or process notes. Do not output JSON, bounding boxes, headings, bullet points or explanations. Reply with the caption only: cohesive prose that may use several paragraphs."""

MAX_NEW_TOKENS = 1024
_THINK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)
_OPEN_THINK_PATTERN = re.compile(r"^.*?</think>", re.DOTALL)
_WRAPPING_QUOTES = ('"', "“", "”", "'")


def build_messages(prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]


def parse_enhancer_output(text: str) -> str:
    """Strip reasoning blocks and wrapping quotes from an enhancer reply."""
    cleaned = _THINK_PATTERN.sub("", text)
    if "</think>" in cleaned:
        cleaned = _OPEN_THINK_PATTERN.sub("", cleaned, count=1)
    cleaned = cleaned.strip()
    if len(cleaned) >= 2 and cleaned[0] in _WRAPPING_QUOTES and cleaned[-1] in _WRAPPING_QUOTES:
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        raise ProviderExecutionError("prompt enhancer returned an empty reply", reason="prompt_enhance_failed")
    return cleaned


__all__ = ["MAX_NEW_TOKENS", "SYSTEM_PROMPT", "build_messages", "parse_enhancer_output"]
