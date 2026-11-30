"""Thin async adapter for the decider service (pplx-decider-flash-v1.2 behind FastAPI on :8020).

Schema per /mnt/pernegg/services/DECIDER_API.md:
Request  (POST {base}/decide):  {"items": [{"question": str, "options": [str, ...], "context": str,
                                           "images": [data-URL, ...]  # optional, not used by default}]}
Response (wrapped):             {"results": [{"probs": [float per option, request order], "choice": int,
                                              "abstain": bool, "confidence": float, "input_tokens": int}],
                                 "temperature": float, "elapsed_s": float}
Errors: 400 bad item / too long, 413 > 64 items, 503 CUDA OOM (retry with fewer items).
If the API changes, adjust only to_payload() / from_response().
"""
from __future__ import annotations

import asyncio
import logging

import httpx

from config import DECIDER_CONCURRENCY, DECIDER_MAX_ITEMS, DECIDER_TIMEOUT_S

log = logging.getLogger("decider")
ITEM_KEYS = ("question", "options", "context", "images")
OOM_MIN_BATCH = 1


def to_payload(items: list[dict]) -> dict:
    out = []
    for it in items:
        d = {k: it[k] for k in ITEM_KEYS if it.get(k) is not None}
        d.setdefault("context", "")
        out.append(d)
    return {"items": out}


def from_response(body, items: list[dict]) -> list[dict]:
    """Normalise to [{"probs": [float per option], "choice": int, "abstain": bool}]."""
    results = body.get("results", body.get("items")) if isinstance(body, dict) else body
    if not isinstance(results, list) or len(results) != len(items):
        raise ValueError(f"decider returned {type(results).__name__} of unexpected length for {len(items)} items")
    out = []
    for it, r in zip(items, results):
        probs = r.get("probs", r.get("probabilities"))
        if isinstance(probs, dict):
            probs = [float(probs.get(o, 0.0)) for o in it["options"]]
        probs = [float(p) for p in probs]
        choice = r.get("choice")
        if isinstance(choice, str):
            choice = it["options"].index(choice)
        if choice is None:
            choice = max(range(len(probs)), key=probs.__getitem__)
        abstain = r.get("abstain")
        if abstain is None:
            abstain = probs[choice] < 0.5
        out.append({"probs": probs, "choice": int(choice), "abstain": bool(abstain),
                    "confidence": r.get("confidence")})
    return out


class _Status(Exception):
    def __init__(self, code: int, text: str):
        super().__init__(f"HTTP {code}: {text[:300]}")
        self.code = code


class DeciderClient:
    def __init__(self, base_url: str, concurrency: int = DECIDER_CONCURRENCY,
                 max_items: int = DECIDER_MAX_ITEMS, timeout: float = DECIDER_TIMEOUT_S):
        # One URL or several, comma-separated (one per decider replica); calls are spread round-robin.
        self.bases = [u.strip().rstrip("/") for u in base_url.split(",") if u.strip()]
        self.base = self.bases[0]
        self._rr = 0
        self.sem = asyncio.Semaphore(concurrency)
        self.max_items = max_items        # lowered for the rest of the run after an OOM
        n = max(16, concurrency + 8)
        self.client = httpx.AsyncClient(timeout=timeout,
                                        limits=httpx.Limits(max_connections=n, max_keepalive_connections=n))
        self.in_flight = 0
        self.requests = 0
        self.items_done = 0
        self.oom_events = 0

    async def health(self) -> dict:
        for b in self.bases:                       # every replica must answer
            r = await self.client.get(f"{b}/health", timeout=10)
            r.raise_for_status()
        r.raise_for_status()
        return r.json()

    async def _post(self, chunk: list[dict]) -> list[dict]:
        """One HTTP call; transient network errors retried here, status errors raised as _Status."""
        last = None
        for attempt in range(4):
            async with self.sem:
                self.in_flight += 1
                try:
                    base = self.bases[self._rr % len(self.bases)]
                    self._rr += 1
                    r = await self.client.post(f"{base}/decide", json=to_payload(chunk))
                except httpx.HTTPError as e:
                    last = e
                else:
                    if r.status_code == 200:
                        self.requests += 1
                        self.items_done += len(chunk)
                        return from_response(r.json(), chunk)
                    if r.status_code in (400, 413, 422, 503):
                        raise _Status(r.status_code, r.text)
                    last = _Status(r.status_code, r.text)
                finally:
                    self.in_flight -= 1
            log.warning("decider call failed (attempt %d): %s", attempt + 1, last)
            await asyncio.sleep(3 * (attempt + 1))
        raise RuntimeError(f"decider failed after retries: {last}")

    async def _run(self, chunk: list[dict]) -> list[dict | None]:
        try:
            return await self._post(chunk)
        except _Status as e:
            if e.code in (503, 413) and len(chunk) > OOM_MIN_BATCH:
                # GPU OOM (or too many items): halve the batch, and keep later batches smaller too
                self.oom_events += 1
                self.max_items = max(OOM_MIN_BATCH, min(self.max_items, len(chunk) // 2))
                log.warning("decider %d on %d items; splitting (max_items now %d)", e.code, len(chunk),
                            self.max_items)
                if e.code == 503:
                    await asyncio.sleep(2)
                mid = len(chunk) // 2
                return (await self._run(chunk[:mid])) + (await self._run(chunk[mid:]))
            if e.code == 503:      # a single item still OOMs: wait and try once more, then give up on it
                await asyncio.sleep(10)
                try:
                    return await self._post(chunk)
                except _Status:
                    log.warning("decider OOM on a single item (%s); left unanswered", chunk[0].get("kind"))
                    return [None]
            if e.code in (400, 422):
                if len(chunk) == 1:
                    log.warning("decider rejected item (%s): %s", chunk[0].get("kind"), e)
                    return [None]
                out: list[dict | None] = []
                for it in chunk:
                    out.extend(await self._run([it]))
                return out
            raise

    async def decide(self, items: list[dict]) -> list[dict | None]:
        """Answer all items (chunked to max_items per call). Items the server cannot answer get None."""
        n = self.max_items
        chunks = [items[i:i + n] for i in range(0, len(items), n)]
        parts = await asyncio.gather(*(self._run(c) for c in chunks))
        return [r for part in parts for r in part]

    async def aclose(self):
        await self.client.aclose()
