# Loom AI · local 9B inference optimization experiment
**Observed on 26 December 2026 · Windows, Intel Arc A750, llama.cpp b13721.**
This is a runtime experiment for Loom's local integration of the third-party Qwen3.5-9B model, not an independently trained Loom 9B. The existing GGUF was unchanged in all nine executions. The model loader identifies Qwen as the base-model organization and reports 8.95B parameters. No model or executable is redistributed here.

## Verified artifacts and scope

- `case-metrics.csv`: 54 measured HTTP completion requests; 6 fixed synthetic smoke-test prompts per execution; five scored instructions and one intentionally length-capped free-text prompt.
- `run-summary.csv`: 9 process executions; aggregates recalculated from captured native server timings and Windows process measurements; 45/45 scored checks, but only five distinct checks repeated nine times.
- Five original Python benchmark scripts, retained byte-for-byte; each passed its `--selftest` parser/fixture check in the cloud. Those tests are not model benchmarks.
- Two Vulkan same-input comparisons preserve emitted token IDs, visible text, and stop conditions for all six cases: 6/6 for cache enabled but 0 checkpoints vs the first reference, and 6/6 for cache enabled with 2 checkpoints vs the confirmation reference. Cross-backend free-text output changes; no generalized parity, accuracy, or quality guarantee.
- Native IDs, generated text, raw logs, local paths and session details are excluded from the public datasets.

All runs used the same installed GGUF and executable, one slot, context 16384, 6 CPU threads, greedy completion, seed 42, and a 16-token generation cap. The six cases include two frozen synthetic history continuations, rather than uncontrolled live conversations: correction, subsequent recall, copying a word, simple arithmetic, and a free-text sample. Model capabilities, long-context quality, and coding ability are not independently validated by these five exact-answer checks.

Original model: Qwen3.5-9B, Q4_K_M GGUF, 5,680,522,464 bytes
SHA-256: `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`
Original server: llama-server.exe (b13721), SHA-256 `fd312169d2c8e477bfee1ee09a9ded4f925e2caee513e1d9bdbd0e94dcaca48e`
References: [Qwen model upstream](https://huggingface.co/Qwen/Qwen3.5-9B); [llama.cpp server documentation, b13721](https://github.com/ggml-org/llama.cpp/blob/b13721/tools/server/README.md).

## Reproduce locally on Windows

Requirements: a working Windows build of llama.cpp b13721 including the installed backend dependencies and the exact local GGUF, Python 3.12+ (standard library only). PyTorch, an external API key, account login, and downloads are not used by the benchmark. The optional WDDM GPU observer requires Windows PowerShell; GPU readings may be unavailable. No GPU-memory or electrical consumption results are published for this experiment.

Open PowerShell in the directory containing these scripts. Set the paths of your **existing** model/server. Each output directory must be new.

```powershell
$server = "C:\path\to\llama-server.exe"
$model  = "C:\path\to\Qwen3.5-9B-Q4_K_M.gguf"
$common = @('--server',$server,'--model',$model,'--rounds','1','--tokens','16','--context','16384','--threads','6','--run-timeout','360')
python -B .\opt9b-bench.py --selftest

# 01 + 02 (reference, then cache enabled with 0 checkpoints)
python -B .\opt9b-bench.py @common --mode both --backend auto --out .\runs\cache0
# 03 (CPU reference)
python -B .\opt9b-bench.py @common --mode reference --backend cpu --out .\runs\cpu
# 04 (CPU device none with 2 checkpoints)
python -B .\opt9b-bench-checkpoint.py @common --mode cache --backend cpu --out .\runs\cpu-device-none
# 05 (CPU Eco, -ngl 0 with 2 checkpoints)
python -B .\opt9b-bench-eco-cpu.py @common --mode cache --backend cpu --out .\runs\eco
# 06 (Vulkan0 microbatch tuning, cache off)
python -B .\opt9b-bench-tuned.py @common --mode reference --backend tuned --out .\runs\vulkan-tuned
# 07 (Vulkan cache with 2 checkpoints)
python -B .\opt9b-bench-checkpoint.py @common --mode cache --backend auto --out .\runs\vulkan-cache2
# 08 + 09 (confirmation B-then-A)
python -B .\opt9b-bench-reverse.py @common --mode both --backend auto --out .\runs\vulkan-confirm
```

The `auto` profile relies on the server's detected backend (Vulkan on the observed machine). Check your local server initialization before interpreting it as GPU inference. Do not compare cold-start values across different devices or settings as though the underlying workload were identical. A machine with different memory amounts or drivers may behave differently. The scripts use an authenticated loopback-only server in offline mode and stop the process they start. Their SHA check applies to the model. Check the original executable hash separately with `Get-FileHash $server -Algorithm SHA256`.

**Keep newly generated raw reports/logs local.** They can contain host-specific paths, temporary ports, masked session-key suffixes, and generated text. Only publish reviewed, allowlisted fields.

## Metric definitions

- `predicted_n` and `decode_ms`: native llama.cpp completion timing counters, not words or characters. Aggregate `decode_tps` = total predicted tokens / total native decode seconds (30 native predicted tokens per six-request process). Native counts may include stop tokens. This is separate from application latency.
- `prompt_n`, `prompt_ms`, `cached`, `slot_tokens`: the server's native prompt processing / cache counters; `logical_input_n` counts the complete, templated input sequence. Reduced processing does not imply reduced input context. Optional old/fast tokenizer counts and timings are blank where not recorded.
- `first_visible_ms`: wall-clock elapsed time until first nonempty SSE text chunk, including prompt processing and HTTP response.
- `total_ms` and `completion_http_total_ms`: completion HTTP request wall time and its sum across the six cases. These exclude startup, model-hash verification, separate template/tokenization requests, and UI time.
- `load_s`: subprocess start to readiness; process-cold, not guaranteed filesystem-cache-cold.
- `working_set_bytes` / `peak_ws_bytes`: Windows resident working set and cumulative process peak; `private_bytes` / `private_bytes_end`: private committed bytes, not total RSS or VRAM. Bytes are exact; a decimal GB is 1,000,000,000 bytes.
- `cpu_s`: process user + kernel CPU seconds during the request, while `cpu_cumulative_s` is the run-end total including model loading. CPU seconds may exceed wall time due to multiple threads and do not measure energy.
- `correct`: exact synthetic expected answer, ignoring case and surrounding whitespace. Blank denotes the deliberately unscored free-text case. `stop` is the native stop reason; `truncated` is the server context-overflow flag, not the 16-token cap.

Results are descriptive measurements from one machine. Confidence intervals, a held-out test battery, controlled thermal conditions, independent power-meter readings and sustained long generations are missing.

## Conclusion

CPU Eco reduces the time to the first visible response on the two repeated-history tests by about 93% compared with the no-cache CPU reference (native cache reuse 509/543 and 539/573 tokens). The six-request completion time falls from 137.36s to 63.64s; process CPU time falls from 814.39 to 387.22 CPU-seconds. However, aggregate native decode throughput falls from 5.19 to 4.51 tok/s, and peak working set rises from 6.046 to 6.150 GB. Compared to the faster Vulkan reference confirmation, CPU Eco increases native decode throughput 0.79 → 4.51 tok/s but its six-request completion time is still longer. On the Vulkan confirmation pair, cache with two checkpoints improves the two follow-up latencies but increases total completion time, 54.83s → 61.50s. Startups and machine load varied.

The simultaneous goal of 90% lower total consumption and 90% higher end-to-end performance without quality loss is **not established**. CPU Eco remains opt-in, not a universal improvement. The existing weights and runtime reference remain the appropriate controls.
