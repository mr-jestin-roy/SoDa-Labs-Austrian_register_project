"""Async client for Chandra OCR 2 on vLLM (OpenAI-compatible chat completions).

First pass: the message layout of the chandra package's own vLLM client (image as a base64 data URL,
then the ocr_layout prompt text), max_tokens 4096, temperature 0.1. The half is sent as stored on disk
(lossless JPEG, no resizing).
Retry (once, only for truncated / looping / non-table answers): repetition_penalty 1.05 and the answer
forced to begin with "<table" via an assistant prefix + vLLM's continue_final_message. If the server
rejects that (HTTP 400), the retry falls back to the prompt alone with an explicit "start with <table>"
instruction, and remembers not to try the prefix again.
"""
from __future__ import annotations

import asyncio
import base64
import logging
import time
from pathlib import Path

import httpx

from config import (OCR_HTTP_ATTEMPTS, OCR_MAX_TOKENS, OCR_TEMPERATURE, OCR_TIMEOUT_S,
                    RETRY_PREFIX, RETRY_REPETITION_PENALTY)
from detectors import clean_content

log = logging.getLogger("chandra")
RETRY_SUFFIX = " Answer with a single HTML table: begin your answer with <table> and use one <tr> per register row."


def join_prefix(continuation: str) -> str:
    """'<table' + continuation. The model often continues with 'border="1">' without a leading space,
    which would give '<tableborder=...' (not a table tag), so add the space where needed."""
    c = continuation
    if c and not c[0].isspace() and c[0] not in ">/":
        c = " " + c
    return RETRY_PREFIX + c


def data_url(path: Path) -> str:
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def build_payload(model: str, prompt: str, image_url: str, retry: bool, prefix: bool,
                  max_tokens: int = OCR_MAX_TOKENS, first_penalty: float | None = None,
                  retry_penalty: float = RETRY_REPETITION_PENALTY) -> dict:
    content = [{"type": "image_url", "image_url": {"url": image_url}},
               {"type": "text", "text": prompt + (RETRY_SUFFIX if retry and not prefix else "")}]
    body = {"model": model, "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens, "temperature": OCR_TEMPERATURE}
    if not retry and first_penalty:
        body["repetition_penalty"] = first_penalty
    if retry:
        body["repetition_penalty"] = retry_penalty
        if prefix:
            body["messages"].append({"role": "assistant", "content": RETRY_PREFIX})
            body["continue_final_message"] = True
            body["add_generation_prompt"] = False
    return body


class ChandraClient:
    def __init__(self, base_url: str, model: str, prompt: str, concurrency: int = 16,
                 max_tokens: int = OCR_MAX_TOKENS, first_penalty: float | None = None,
                 retry_penalty: float = RETRY_REPETITION_PENALTY):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.models_url = base_url.rstrip("/") + "/models"
        self.model = model
        self.prompt = prompt
        n = max(16, concurrency + 8)
        self.client = httpx.AsyncClient(timeout=OCR_TIMEOUT_S,
                                        limits=httpx.Limits(max_connections=n, max_keepalive_connections=n))
        self.max_tokens, self.first_penalty, self.retry_penalty = max_tokens, first_penalty, retry_penalty
        self.prefix_supported = True
        self.in_flight = 0

    async def health(self) -> dict:
        r = await self.client.get(self.models_url, timeout=10)
        r.raise_for_status()
        return r.json()

    async def ocr(self, image: Path, retry: bool = False) -> dict:
        img = await asyncio.to_thread(data_url, image)
        last_err = None
        for attempt in range(OCR_HTTP_ATTEMPTS):
            prefix = retry and self.prefix_supported
            body = build_payload(self.model, self.prompt, img, retry, prefix, self.max_tokens,
                                 self.first_penalty, self.retry_penalty)
            t0 = time.time()
            self.in_flight += 1
            try:
                r = await self.client.post(self.url, json=body)
            except httpx.HTTPError as e:
                last_err = f"{type(e).__name__}: {e}"
                log.warning("%s attempt %d: %s", image.name, attempt + 1, last_err)
                await asyncio.sleep(5 * (attempt + 1))
                continue
            finally:
                self.in_flight -= 1
            if r.status_code == 400 and prefix:
                log.warning("server rejected continue_final_message (%s); retrying without the prefix",
                            r.text[:200])
                self.prefix_supported = False
                continue
            if r.status_code >= 500 or r.status_code == 429:
                last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                log.warning("%s attempt %d: %s", image.name, attempt + 1, last_err)
                await asyncio.sleep(5 * (attempt + 1))
                continue
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
            j = r.json()
            ch = j["choices"][0]
            text = clean_content(ch["message"].get("content") or "")
            if prefix and not text.lstrip().lower().startswith("<table"):
                text = join_prefix(text)
            usage = j.get("usage") or {}
            return {"content": text, "finish_reason": ch.get("finish_reason"),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "seconds": round(time.time() - t0, 2),
                    "mode": ("retry_prefix" if prefix else "retry_prompt") if retry else "first"}
        raise RuntimeError(f"OCR failed after {OCR_HTTP_ATTEMPTS} attempts: {last_err}")

    async def aclose(self):
        await self.client.aclose()
