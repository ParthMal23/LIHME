# CPU performance baseline

Rows are appended by `lihme bench`. Machine: i7-1165G7 (4 cores / 8 threads), 15.6 GB RAM, no GPU, Windows 11. Prefill tok/s is prompt tokens over time-to-first-token; gen tok/s is streamed chunks after the first over the remaining time.

## Background work and the chat (review finding C1)

Measured 2026-10-31 with `tests/test_llamacpp_warm.py` (slow), Qwen2.5-3B Q4_K_M, n_ctx 4096, same machine.

- **Cancel latency.** `complete_json` streams and checks `cancel` on every token. llama.cpp's own prefill is one blocking eval with no callback, and `stopping_criteria` runs only after sampling. So the runtime evaluates the prompt itself in 64-token slices (`PREFILL_SLICE`) and checks `cancel` between slices. `create_chat_completion` then finds the prompt cached and evaluates only its last token. Cancelling a 1,657-token extraction prompt during prefill took 0.99 s. The worst case is one slice, about 2.4 s at 27 tok/s.
- **Warm chat state.** Before the first background call after a foreground stream, the chat context is snapshotted with `save_state()` (0.17 s; the transient copy of the logits buffer is about 300 MB). The next `stream_chat` restores it. After a background extraction call, the next foreground prompt of 768 tokens re-evaluated 17 tokens, and time to first token was 0.76 s. Without the restore, all 768 tokens are prefilled again, which takes about 18 s.
- **Memory.** The held snapshot is the KV state of the conversation, about 36 KB per token. That is about 70 MB for 2,000 tokens, and about 150 MB at a full 4,096-token context.
- **Ollama.** `complete_json` streams too, and checks `cancel` between chunks. Closing the response stops generation on the server.

## Bench rows

| date | runtime | model | n_threads | prompt tokens | prefill tok/s | gen tok/s | TTFT s |
|---|---|---|---|---|---|---|---|
| 2026-10-25 | llamacpp | qwen2.5-3b-instruct-q4_k_m.gguf | 8 | 1000 | 27.1 | 8.64 | 36.85 |
| 2026-10-25 | llamacpp | qwen2.5-3b-instruct-q4_k_m.gguf | 4 | 1000 | 23.5 | 6.83 | 42.50 |
| 2026-10-31 | llamacpp | qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf | 8 | 1000 | 13.5 | 3.27 | 74.15 |
