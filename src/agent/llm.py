"""Groq LLM factory with retry and fallback model support."""

from __future__ import annotations

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()


def get_llm(temperature: float = 0.1, with_fallback: bool = True):
    """Return a Groq ChatGroq instance configured with retries and optional fallback."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set in environment or .env file.")

    primary_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
    fallback_model = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b").strip()

    primary = ChatGroq(
        model=primary_model,
        api_key=api_key,
        temperature=temperature,
        max_retries=2,
    )
    if not with_fallback or fallback_model == primary_model:
        return primary

    fallback = ChatGroq(
        model=fallback_model,
        api_key=api_key,
        temperature=temperature,
        max_retries=2,
    )
    return primary.with_fallbacks([fallback])
