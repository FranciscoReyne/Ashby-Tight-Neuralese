"""
experiment_qwen_latency.py
Measures real warm-started 24-token Natural Language generation latency
using local Qwen2.5-3B via Ollama (/api/generate).
"""

import os
import json
import time
import urllib.request
import numpy as np

MODEL_NAME = "qwen2.5:3b"
N_WARM_RUNS = 10
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"


def call_ollama(prompt: str) -> tuple[float, int, str]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": 24, "temperature": 0.0},
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    resp = json.loads(opener.open(req, timeout=120).read())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms, int(resp.get("eval_count", 0)), resp.get("response", "").strip()


def main():
    # Warm-up call to load model weights into memory
    w_ms, w_tok, _ = call_ollama("Output 4 binary flags for priority=1, zone=0, resource=1, urgency=0.")
    print(f"Warm-up call: {w_ms:.2f} ms ({w_tok} tokens)")

    latencies = []
    tokens = []
    for i in range(N_WARM_RUNS):
        c = [(i >> b) & 1 for b in range(4)]
        prompt = f"State priority={c[0]}, zone={c[1]}, resource={c[2]}, urgency={c[3]}. Reply in one concise sentence."
        ms, tok, _ = call_ollama(prompt)
        latencies.append(ms)
        tokens.append(tok)
        print(f"  Run {i+1:2d}: {ms:7.2f} ms ({tok} tokens)")

    mean_ms = float(np.mean(latencies))
    std_ms = float(np.std(latencies, ddof=1))
    out = {
        "model": MODEL_NAME,
        "n_runs": N_WARM_RUNS,
        "warmup_ms": w_ms,
        "mean_ms": mean_ms,
        "std_ms": std_ms,
        "mean_tokens": float(np.mean(tokens)),
        "latencies_ms": latencies,
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen_latency_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Qwen2.5-3B warm latency (24 tokens): {mean_ms:.2f} +/- {std_ms:.2f} ms")


if __name__ == "__main__":
    main()
