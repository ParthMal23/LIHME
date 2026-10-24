# CPU performance baseline

Rows are appended by `lihme bench`. Machine: i7-1165G7 (4 cores / 8 threads), 15.6 GB RAM, no GPU, Windows 11. Prefill tok/s is prompt tokens over time-to-first-token; gen tok/s is streamed chunks after the first over the remaining time.

| date | runtime | model | n_threads | prompt tokens | prefill tok/s | gen tok/s | TTFT s |
|---|---|---|---|---|---|---|---|
| 2026-10-25 | llamacpp | qwen2.5-3b-instruct-q4_k_m.gguf | 8 | 1000 | 27.1 | 8.64 | 36.85 |
| 2026-10-25 | llamacpp | qwen2.5-3b-instruct-q4_k_m.gguf | 4 | 1000 | 23.5 | 6.83 | 42.50 |
