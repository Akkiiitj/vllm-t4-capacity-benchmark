# vLLM T4 Capacity Benchmark (`Qwen2.5-0.5B-Instruct`)

## Why
Capacity-planning experiment for **Inframind** (Kubernetes alert-storm incident summarization). Before guessing GPU sizing for concurrent alerts, I benchmarked a small model served via vLLM on a single Tesla T4 to find where throughput plateaus and where tail latency (P95 TTFT / E2E) starts spiking.

## Setup
- **Model:** `Qwen/Qwen2.5-0.5B-Instruct`
- **Precision:** FP16 (`--dtype float16`, Tesla T4 does not support BF16)
- **Hardware:** NVIDIA Tesla T4 (Kaggle)
- **Tool:** `vllm bench serve`
- **Lengths:** `256` input tokens / `128` output tokens (`--max-model-len 2048`)
- **Concurrency levels:** `1, 8, 16, 32` (`num_prompts = max(40, c * 4)`)
- **Workloads:** `random` (`--random-prefix-len 0`) vs. `shared_prefix` (`--random-prefix-len 128`)

## Results

![Throughput and TTFT P95 Latency vs Concurrency](benchmark_charts.png)

| workload      |   concurrency |      rps |   output_tps |   ttft_p50_ms |   ttft_p95_ms |   tpot_p50_ms |   e2e_p95_ms |
|:--------------|--------------:|---------:|-------------:|--------------:|--------------:|--------------:|-------------:|
| random        |             1 |  1.07    |      136.60  |       31.70   |       35.88   |       6.84    |     1022.24  |
| random        |             8 |  7.84    |     1004.04  |       60.85   |      114.76   |       7.41    |     1094.41  |
| random        |            16 | 11.37    |     1455.09  |      186.41   |      206.16   |       9.69    |     1450.52  |
| random        |            32 | 15.68    |     2006.48  |      202.33   |      472.12   |      13.76    |     2321.53  |
| shared_prefix |             1 |  1.10    |      141.26  |       39.33   |       42.02   |       6.72    |      948.11  |
| shared_prefix |             8 |  7.44    |      952.51  |       71.61   |      140.55   |       7.75    |     1154.56  |
| shared_prefix |            16 |  9.66    |     1236.25  |      304.31   |      457.99   |      10.92    |     1743.72  |
| shared_prefix |            32 | 12.57    |     1609.26  |      463.64   |      807.67   |      16.64    |     2765.00  |

## Takeaways
- **Near-linear scaling up to 8 concurrent requests:** On `random` prompts, output throughput jumped from **136.6 → 1,004.0 tok/s** (~7.4×) from concurrency 1 to 8 while P95 TTFT stayed under **115 ms** and E2E P95 barely moved (**1,022 → 1,094 ms**).
- **Clear latency knee past 8–16:** Pushing `random` concurrency to 32 raised throughput to **2,006.5 tok/s** (~14.7× over c=1), but P95 TTFT jumped to **472 ms** (~13×), TPOT doubled (**6.8 → 13.8 ms**), and E2E P95 crossed **2.3 s**.
- **Sweet spot for Inframind alert-storm sizing:** On a single Tesla T4 (FP16), keeping concurrency around **8** preserves snappy triage latency (~1.1 s E2E P95) before queuing pressure dominates.
- **Unexpected `shared_prefix` regression:** At concurrency 16–32, the 128-token `shared_prefix` workload delivered *lower* throughput (**1,609 vs. 2,006 tok/s** at c=32) and *higher* P95 TTFT (**808 vs. 472 ms**), indicating that prefix-caching/scheduling overhead outweighed reuse gains on a 0.5B model with a short 128-token prefix. A natural follow-up is testing longer shared system prompts (1,024+ tokens) and comparing with prefix caching toggled off.

## Artifacts
- `vllm_t4_benchmark.ipynb` — Kaggle notebook used to run the server, sweep, and plots
- `summary.csv` — Raw aggregated benchmark metrics
- `benchmark_charts.png` — Throughput and TTFT P95 plots
