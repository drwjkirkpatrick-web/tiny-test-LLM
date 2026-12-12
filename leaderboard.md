# tiny-test-LLM — TTL-CLK-001 results

Task: iterative Python ASCII 12-hour clock (hour/minute/second hands),
Serena agent bridge available. Score /10 = grader.py. tok/s = server
print_timings, completion tokens / gen wall time.

| # | model | score | gen tok/s | prompt tok/s | gen tok | turns | tools | status |
|---|-------|-------|-----------|--------------|---------|-------|-------|--------|
| 1 | NeoHorse-1-4B-Q4_K_M | 7.8 | 16.13 | 425.39 | 2760 | 3 | 2 | ok |
| 2 | smallthinker-3b | 7.5 | 23.11 | 737.05 | 1258 | 1 | 0 | ok |
| 3 | gemma-4-E4B-it-qat-UD-Q4_K_XL | 7.2 | 16.08 | 776.69 | 15446 | 10 | 10 | ok |
| 4 | lfm2.5-2.6b | 6.3 | 27.78 | 740.22 | 5249 | 1 | 0 | ok |
| 5 | Qwen3-4B-Q4_K_M | 6.3 | 14.5 | 568.39 | 8219 | 2 | 1 | ok |
| 6 | mistral-7b-q4_k_m | 6.0 | 12.63 | 318.53 | 951 | 1 | 0 | ok |
| 7 | gemma3-1b | 4.4 | 36.67 | 37.01 | 490 | 1 | 0 | ok |
| 8 | Agents-A1-4B-Q4_K_M | 4.0 | 16.18 | 425.38 | 2184 | 3 | 2 | ok |
| 9 | gemma-3n-E2B-it-Q4_K_M | 3.3 | 27.03 | 430.24 | 894 | 1 | 0 | ok |
| 10 | gemma-4-E2B-it-Q4_K_M | 3.0 | 23.53 | 1075.18 | 2421 | 1 | 0 | ok |
| 11 | hermes3-3b-q5 | 3.0 | 19.73 | 719.52 | 722 | 1 | 0 | ok |
| 12 | HuggingFaceTB_SmolLM3-3B-Q4_K_M | 3.0 | 23.44 | 747.92 | 1834 | 1 | 0 | ok |
| 13 | granite4-3b | 3.0 | 20.43 | 611.89 | 856 | 1 | 0 | ok |
| 14 | Qwen_Qwen3.5-4B-Q4_K_M | 3.0 | 15.59 | 419.69 | 1828 | 3 | 2 | ok |
| 15 | Qwen3-1.7B.Q4_K_M | 2.8 | 31.52 | 1267.14 | 7402 | 1 | 0 | ok |
| 16 | stablelm-zephyr | 2.8 | 23.81 | 767.37 | 769 | 1 | 0 | ok |
| 17 | qwen2.5-coder-3b | 2.8 | 23.14 | 759.0 | 567 | 1 | 0 | ok |
| 18 | Lythri-4B-A2B-Q5_K_M | 2.8 | 20.9 | 1885.37 | 1617 | 1 | 0 | ok |
| 19 | granite-4.2-3b-Q4_K_M | 2.8 | 19.87 | 593.43 | 2940 | 1 | 0 | ok |
| 20 | Spark-X2.5-4B-Q4_K_M | 2.8 | 15.75 | 488.83 | 13821 | 0 | 0 | ok |
| 21 | LFM2.5-VL-3B-Q4_K_M | 2.5 | 27.67 | 908.62 | 532 | 1 | 0 | ok |
| 22 | hermes3-3b-q4 | 1.9 | 23.23 | 741.42 | 303 | 1 | 0 | ok |
| 23 | tiny-aya-global-q4_k_m | 1.8 | 20.54 | 632.25 | 485 | 1 | 0 | ok |
| 24 | VibeThinker-3B.Q4_K_M | 1.4 | 22.15 | 767.85 | 2640 | 1 | 0 | ok |
| 25 | Llama-3.2-1B-Instruct.Q4_K_M | 0.0 | 43.61 | 59.95 | 112 | 1 | 0 | ok |
| 26 | deepseek-r1-1.5b | 0.0 | 32.25 | 1280.36 | 23752 | 3 | 0 | ok |
| 27 | starcoder2-3b | 0.0 | 32.04 | 732.74 | 15472 | 2 | 0 | ok |
| 28 | Qwen_Qwen3.5-2B-Q4_K_M | 0.0 | 31.53 | 727.58 | 2428 | 1 | 0 | ok |
| 29 | MiniCPM5-2B-Q4_K_M | 0.0 | 29.54 | 932.98 | 2732 | 2 | 0 | ok |
| 30 | phi3-3.8b | 0.0 | 29.34 | 31.43 | 377 | 1 | 0 | ok |
| 31 | granite3.2-2b | 0.0 | 29.29 | 756.79 | 631 | 1 | 0 | ok |
| 32 | codegemma-2b | 0.0 | 28.91 | 1205.95 | 15 | 1 | 0 | ok |
| 33 | gemma-4-E2B-it-Q4_0 | 0.0 | 26.98 | 1753.99 | 16214 | 10 | 10 | ok |
| 34 | gemma2-2b | 0.0 | 24.32 | 32.85 | 117 | 1 | 0 | ok |
| 35 | ministral-3b-instruct-q5_k_m | 0.0 | 23.71 | 728.57 | 4419 | 1 | 0 | ok |
| 36 | Llama-3.2-3B-Instruct.Q4_K_M | 0.0 | 23.49 | 36.72 | 501 | 1 | 0 | ok |
| 37 | llama3.2-3b-bench | 0.0 | 23.25 | 38.52 | 622 | 1 | 0 | ok |
| 38 | qwen2.5-3b | 0.0 | 23.14 | 749.57 | 1004 | 1 | 0 | ok |
| 39 | NVIDIA-Nemotron-3-Nano-4B-Q4_K_M | 0.0 | 22.97 | 495.22 | 3096 | 1 | 0 | ok |
| 40 | Ministral-3-3B-Reasoning-2512-Q4_K_M | 0.0 | 20.39 | 678.41 | 4151 | 1 | 0 | ok |
| 41 | granite4.1-3b | 0.0 | 20.29 | 611.17 | 1760 | 1 | 0 | ok |
| 42 | rwkv7-2.9B-world-q8_0 | 0.0 | 18.37 | 422.58 | 20 | 1 | 0 | ok |
| 43 | Shieldstral-1.0-3B-Q4_K_M | 0.0 | 17.21 | 691.92 | 2 | 1 | 0 | ok |
| 44 | DeepSeek-R1-Distill-Llama-8B-Q2_K | 0.0 | 15.41 | 244.12 | 948 | 1 | 0 | ok |
| 45 | deepseek-r1-7b | 0.0 | 13.96 | 262.95 | 1345 | 1 | 0 | ok |
| 46 | gemma-4-E4B-it-Q4_K_M | 0.0 | 13.07 | 456.89 | 2531 | 4 | 2 | ok |
| 47 | qwen2.5-7b-instruct-q4_k_m | 0.0 | 11.57 | 363.21 | 739 | 2 | 0 | ok |
| 48 | llama3.1-8b-q4_k_m | 0.0 | 11.54 | 331.15 | 665 | 2 | 1 | ok |
| 49 | Qwen2.5-Coder-7B-Instruct-Q4_K_M | 0.0 | 11.27 | 364.0 | 22 | 1 | 0 | ok |
| 50 | Qwen_Qwen3.5-9B-Q3_K_S | 0.0 | 11.19 | 224.19 | 1181 | 3 | 1 | ok |
| 51 | granite-4.2-8b-IQ3_M | 0.0 | 9.28 | 245.95 | 4777 | 10 | 5 | ok |
| 52 | Nanbeige4.2-3B-Q4_K_M | 0.0 | - | - | - | - | 0 | load_failed |
| 53 | Phi-4-mini-instruct.Q4_K_M | 0.0 | - | - | - | - | 0 | load_failed |
| 54 | Qwen3-VL-4B-Instruct-Q4_K_M | 0.0 | - | - | - | - | 0 | load_failed |
| 55 | granite3-dense-2b | 0.0 | - | - | - | 1 | 0 | ok |
| 56 | orca-mini-3b | 0.0 | - | 142.34 | - | 1 | 0 | ok |
