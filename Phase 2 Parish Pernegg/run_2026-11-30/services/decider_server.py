"""FastAPI wrapper around perplexity-ai/pplx-decider-flash-v1.2 (model card reference path, fast=False).

One question per request (the card's recommended default for this model). Each item is mapped to the card's
Decisions-API request:
    {"state": context,
     "questions": {"q": {"type": "choice", "instructions": question, "criteria": {option: None, ...}}},
     "images": [...]}                       # images only if given
Probabilities = softmax(readout_logits[valid options] / T), T = decision_config.json temperature (1.5539...),
computed by pplx_decider.Decider.decide (applied exactly once, softmax over the question's valid options only).
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

REPO = "perplexity-ai/pplx-decider-flash-v1.2"
REVISION = "281b36bf3a1107754a1c9ad5ae30851ac83579c3"
MAX_ITEMS = int(os.environ.get("DECIDER_MAX_ITEMS", "64"))
ABSTAIN_BELOW = float(os.environ.get("DECIDER_ABSTAIN_BELOW", "0.5"))
# Padded tokens per forward pass of the reference path (card default 32768 OOMs next to Chandra at 0.72).
BATCH_TOKENS = int(os.environ.get("DECIDER_BATCH_TOKENS", "8192"))

from huggingface_hub import snapshot_download  # noqa: E402

CHECKPOINT = Path(snapshot_download(REPO, revision=REVISION))
sys.path.insert(0, str(CHECKPOINT / "source" / "src"))
from pplx_decider import Decider, LengthError, RequestError  # noqa: E402

import torch  # noqa: E402

decider = Decider.from_pretrained(CHECKPOINT, device="cuda", fast=False, max_length=32768,
                                  batch_tokens=BATCH_TOKENS)
LOCK = threading.Lock()
app = FastAPI(title="pplx-decider-flash-v1.2")


class Item(BaseModel):
    question: str
    options: list[str] = Field(min_length=1, max_length=255)
    context: str = ""
    images: list[str] | None = None  # optional: data:image/...;base64,... URLs (or paths on the server)


class DecideIn(BaseModel):
    items: list[Item] = Field(min_length=1)
    temperature: float | None = None  # optional override; default = calibrated temperature from the card


def to_request(item: Item) -> dict:
    if len(set(item.options)) != len(item.options):
        raise HTTPException(400, f"duplicate option strings in item: {item.options}")
    req = {
        "state": item.context,
        "questions": {"q": {"type": "choice", "instructions": item.question,
                            "criteria": {opt: None for opt in item.options}}},
    }
    if item.images:
        req["images"] = item.images
    return req


@app.get("/health")
def health():
    return {"status": "ok", "model": REPO, "revision": REVISION, "temperature": decider.temperature,
            "max_items": MAX_ITEMS, "batch_tokens": BATCH_TOKENS, "abstain_below": ABSTAIN_BELOW, "path": "reference (fast=False)"}


@app.post("/decide")
def decide(body: DecideIn):
    if len(body.items) > MAX_ITEMS:
        raise HTTPException(413, f"at most {MAX_ITEMS} items per call")
    requests = [to_request(it) for it in body.items]
    t0 = time.time()
    try:
        with LOCK:
            responses = decider.decide(requests, temperature=body.temperature)
    except (RequestError, LengthError) as exc:
        raise HTTPException(400, str(exc))
    except torch.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        raise HTTPException(503, f"CUDA out of memory; retry with fewer/shorter items: {exc}")
    results = []
    for item, resp in zip(body.items, responses):
        ans = resp["answers"]["q"]
        probs = [ans["probabilities"][opt] for opt in item.options]
        choice = max(range(len(probs)), key=probs.__getitem__)
        results.append({"probs": probs, "choice": choice, "abstain": probs[choice] < ABSTAIN_BELOW,
                        "confidence": ans["confidence"], "input_tokens": resp["usage"]["input_tokens"]})
    return {"results": results, "temperature": body.temperature or decider.temperature,
            "elapsed_s": round(time.time() - t0, 3)}
