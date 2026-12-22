"""LLM client with disk caching and rate-limit retries (Gemini or Ollama)."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import requests
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config.yaml"
DEFAULT_CACHE_DIR = ROOT / "cache"

load_dotenv(ROOT / ".env")


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _cache_key(provider: str, model: str, temperature: float, prompt: str) -> str:
    payload = json.dumps(
        {
            "provider": provider,
            "model": model,
            "temperature": temperature,
            "prompt": prompt,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    markers = ("429", "rate limit", "resource_exhausted", "quota", "503", "timeout", "temporarily unavailable")
    return any(m in msg for m in markers)


def _call_gemini(model: str, temperature: float, prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Copy .env.example to .env and set your Gemini API key."
        )

    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=60_000),
    )
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=temperature),
    )
    return (response.text or "").strip()


def _call_ollama(model: str, temperature: float, prompt: str) -> str:
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    url = f"{host}/api/generate"
    resp = requests.post(
        url,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        },
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    return str(data.get("response", "")).strip()


def complete(
    prompt: str,
    cfg: dict[str, Any] | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    max_retries: int = 4,
    base_delay: float = 2.0,
) -> str:
    """Call the configured LLM provider with SHA-256 disk caching and backoff retries."""
    if cfg is None:
        cfg = load_config()

    provider = str(cfg.get("llm_provider", "gemini")).strip().lower()
    model = str(cfg.get("llm_model", "")).strip()
    temperature = float(cfg.get("temperature", 0))

    if provider not in {"gemini", "ollama"}:
        raise ValueError(f"Unsupported llm_provider: {provider!r} (expected 'gemini' or 'ollama')")
    if not model:
        raise RuntimeError(
            "llm_model is empty in config.yaml. Set it to a model your account offers "
            "(for example: gemini-2.5-flash or llama3.2:3b)."
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _cache_key(provider, model, temperature, prompt)
    cache_path = cache_dir / f"{key}.json"

    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return str(cached["response"])

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            if provider == "gemini":
                text = _call_gemini(model, temperature, prompt)
            else:
                text = _call_ollama(model, temperature, prompt)

            cache_path.write_text(
                json.dumps(
                    {
                        "provider": provider,
                        "model": model,
                        "temperature": temperature,
                        "response": text,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            return text
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries and _is_retryable_error(exc):
                delay = base_delay * (2**attempt)
                print(f"Transient LLM error ({exc}); retrying in {delay:.1f}s...")
                time.sleep(delay)
                continue
            raise

    raise RuntimeError(f"LLM call failed after retries: {last_exc}")
