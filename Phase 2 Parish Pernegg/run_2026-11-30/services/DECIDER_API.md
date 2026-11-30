# Decider API (127.0.0.1:8020)

Model: `perplexity-ai/pplx-decider-flash-v1.2` @ `281b36bf3a1107754a1c9ad5ae30851ac83579c3`
(Qwen3.5-4B base, bf16). Served by `/mnt/pernegg/services/decider_server.py` (FastAPI, one worker,
one global lock) using the model card's own `pplx_decider.Decider` reference path (`fast=False`,
transformers 5.17.0 / torch 2.14.0 as pinned by the card, venv `/mnt/pernegg/venv-decider`),
`max_length=32768` (the training length), `batch_tokens=8192` (env `DECIDER_BATCH_TOKENS`; the card's default
32768 runs out of GPU memory next to Chandra at 0.72 utilization). (`expandable_segments` is not usable: the vGPU returns CUDA error 801.)

## How the card says to call the model (and how this service maps to it)

The card's native request is `{"state": ..., "questions": {"<id>": {"type": "choice"|"noul"|"score",
"instructions": ..., "criteria": ...}}, "images": [...]}`. The card recommends **one question per request**
for this model, so each item here becomes one native request:

```
{"state": context,
 "questions": {"q": {"type": "choice", "instructions": question,
                     "criteria": {option_1: null, option_2: null, ...}}},
 "images": images}            # only if given
```

The model sees the options in the order you give, labelled `A`, `B`, ... (1 to 255 options). Option
strings must be unique within an item (they are the keys of `criteria`). A single readout head scores
the answer codes at a marker token after the question; non-option codes are ignored.

**Probabilities:** `softmax(logits_of_valid_options / T)` with the calibrated temperature
`T = 1.5539092221462472` from `decision_config.json`, applied exactly once (done inside `Decider.decide`).

**Abstain:** the card defines no abstain mechanism. This service sets `abstain = max(probs) < 0.5`
(change with env `DECIDER_ABSTAIN_BELOW`). The card's own `confidence` is returned too:
`(p_max - 1/n) / (1 - 1/n)`, clipped to [0, 1].

## GET /health

```json
{"status": "ok", "model": "perplexity-ai/pplx-decider-flash-v1.2", "revision": "281b36bf...",
 "temperature": 1.5539092221462472, "max_items": 64, "batch_tokens": 8192, "abstain_below": 0.5, "path": "reference (fast=False)"}
```

## POST /decide

Request (1 to 64 items per call; all items of a call run under one lock as one `decide` batch):

```json
{
  "items": [
    {"question": "Which register type is this page?",
     "options": ["baptism", "marriage", "death", "other"],
     "context": "OCR text of the page ...",
     "images": ["data:image/jpeg;base64,..."]}
  ],
  "temperature": null
}
```

- `question` (str, required): shown as the question's instructions.
- `options` (list[str], 1..255, unique, required).
- `context` (str, default ""): the card's `state`.
- `images` (optional list of `data:image/...;base64,...` URLs, or paths on the server): placed before the
  text; resized to at most 1.6 MP. Leave out for text-only decisions.
- `temperature` (optional float): overrides the calibrated temperature. Leave null for calibrated probabilities.

Response (results in the same order as items):

```json
{
  "results": [
    {"probs": [0.91, 0.04, 0.03, 0.02], "choice": 0, "abstain": false,
     "confidence": 0.88, "input_tokens": 143}
  ],
  "temperature": 1.5539092221462472,
  "elapsed_s": 0.21
}
```

- `probs`: probability per option, in the request's option order (sums to 1).
- `choice`: index of the most probable option.
- `abstain`: `true` when `max(probs) < 0.5`.
- `confidence`, `input_tokens`: from the card's response (`usage.input_tokens`).

Errors: 400 (duplicate options, schema error, or an item longer than 32768 tokens), 413 (more than 64 items),
422 (malformed JSON body), 503 (CUDA out of memory: retry with fewer or shorter items).
