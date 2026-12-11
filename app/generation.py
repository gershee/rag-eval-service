"""Optional pluggable answer generation (disabled by default via GENERATION_PROVIDER=none)."""

from __future__ import annotations

from collections.abc import Sequence

import httpx

from app.config import Settings


class GenerationDisabledError(RuntimeError):
    """Raised when POST /ask is called while GENERATION_PROVIDER=none."""


class GenerationConfigError(ValueError):
    """Raised when openai-compatible generation is enabled without required env settings."""


def build_rag_prompt(query: str, chunks: Sequence[dict]) -> list[dict[str, str]]:
    """Build system + user messages grounding the answer in retrieved NYC DOHMH excerpts."""
    context_blocks = []
    for idx, hit in enumerate(chunks, start=1):
        context_blocks.append(f"[{idx}] ({hit['doc_id']} | {hit['title']})\n{hit['text']}")
    context_str = "\n\n---\n\n".join(context_blocks)
    return [
        {
            "role": "system",
            "content": (
                "You are a factual NYC restaurant compliance assistant. Answer the question "
                "using ONLY the provided excerpts and cite excerpt numbers like [1]. "
                "If the excerpts do not contain the answer, reply exactly: "
                '"I can\'t answer that from the provided documents."'
            ),
        },
        {
            "role": "user",
            "content": f"Question: {query}\n\nExcerpts:\n{context_str}",
        },
    ]


async def generate_answer(query: str, chunks: Sequence[dict], settings: Settings) -> str:
    """Generate an answer using an OpenAI-compatible chat/completions endpoint."""
    if settings.generation_provider == "none":
        raise GenerationDisabledError(
            "Generation is disabled (GENERATION_PROVIDER=none). "
            "Use GET /search for retrieval, or set GENERATION_PROVIDER=openai-compatible."
        )

    if not settings.generation_base_url or not settings.generation_model:
        raise GenerationConfigError(
            "GENERATION_BASE_URL and GENERATION_MODEL must be set when "
            "GENERATION_PROVIDER=openai-compatible."
        )

    api_key = (
        settings.generation_api_key.get_secret_value()
        if settings.generation_api_key is not None
        else ""
    )
    if not api_key:
        raise GenerationConfigError(
            "GENERATION_API_KEY must be set when GENERATION_PROVIDER=openai-compatible."
        )

    endpoint = settings.generation_base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": settings.generation_model,
        "messages": build_rag_prompt(query, chunks),
        "temperature": 0.1,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=settings.generation_timeout_seconds) as client:
        resp = await client.post(endpoint, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()

    return str(data["choices"][0]["message"]["content"]).strip()
