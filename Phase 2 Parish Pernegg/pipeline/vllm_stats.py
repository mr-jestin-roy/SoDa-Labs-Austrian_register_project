#!/usr/bin/env python3
"""Print latency/throughput stats from a vLLM server's Prometheus /metrics.

    python3 vllm_stats.py [http://127.0.0.1:8010/metrics]
Histograms: mean plus approximate p50/p90/p99 (upper bucket bound). Counters are
cumulative since the server started.
"""
import collections
import re
import sys
import urllib.request

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8010/metrics"
text = urllib.request.urlopen(url, timeout=10).read().decode()

scalars = collections.defaultdict(float)
buckets = collections.defaultdict(lambda: collections.defaultdict(float))
for line in text.splitlines():
    if line.startswith("#"):
        continue
    m = re.match(r"(vllm:[a-zA-Z_:]+?)(?:\{([^}]*)\})? ([0-9.eE+-]+|NaN)$", line.strip())
    if not m or m.group(3) == "NaN":
        continue
    name, labels, value = m.group(1), m.group(2) or "", float(m.group(3))
    if name.endswith("_bucket"):
        le = re.search(r'le="([^"]+)"', labels).group(1)
        buckets[name[:-7]][float("inf") if le == "+Inf" else float(le)] += value
    else:
        scalars[name] += value


def pct(hist, p):
    items = sorted(buckets[hist].items())
    total = items[-1][1] if items else 0
    for le, c in items:
        if total and c >= p * total:
            return le
    return float("nan")


print(f"{'metric':32s} {'n':>6s} {'mean':>9s} {'p50<=':>8s} {'p90<=':>8s} {'p99<=':>8s}")
for k in ["time_to_first_token_seconds", "inter_token_latency_seconds", "e2e_request_latency_seconds",
          "request_queue_time_seconds", "request_prefill_time_seconds", "request_decode_time_seconds",
          "request_prompt_tokens", "request_generation_tokens"]:
    h = "vllm:" + k
    n, total = scalars[h + "_count"], scalars[h + "_sum"]
    if n:
        print(f"{k:32s} {int(n):6d} {total / n:9.3f} {pct(h, .5):8g} {pct(h, .9):8g} {pct(h, .99):8g}")

print()
for k in ["prompt_tokens_total", "generation_tokens_total", "num_requests_running", "num_requests_waiting",
          "kv_cache_usage_perc", "prefix_cache_queries_total", "prefix_cache_hits_total"]:
    if "vllm:" + k in scalars:
        print(f"{k:32s} {scalars['vllm:' + k]:.4f}")
q, h = scalars.get("vllm:prefix_cache_queries_total"), scalars.get("vllm:prefix_cache_hits_total")
if q:
    print(f"{'prefix_cache_hit_rate':32s} {h / q:.3f}")
n = scalars.get("vllm:e2e_request_latency_seconds_count")
if n:
    print(f"{'mean decode tok/s per request':32s} "
          f"{scalars['vllm:request_generation_tokens_sum'] / scalars['vllm:request_decode_time_seconds_sum']:.1f}")
