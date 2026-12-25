# Contributing to `spark.cu`

Thank you for helping push bare-metal CUDA 13 inference on NVIDIA DGX Spark (`GB10 sm_121a`) and Blackwell GPUs!

## Ground Rules for Pull Requests

1. **Evidence before claims:**
   - Any PR touching CUDA kernels, quantization, speculative decoding, KV caching, or prefill **must include measured before/after numbers** on real hardware (`--eval-kl-cmp`, `--profile`, `benchmarks/eval_suite.py`, `benchmarks/test_parity.py`, or `benchmarks/test_agentic_kv_cache.py`).
   - **Fidelity gate:** Changes targeting `v9-lossless` / `v10-lossless` must not regress 262K full-vocab KL divergence (`MeanKL <= 0.010`, `Top-5 = 100.00%`) or the `7/7` production parity suite.
2. **Keep PRs focused and reviewable:**
   - One clear bugfix or feature per PR; avoid mixing formatting churn with kernel/logic changes.
   - Never commit model weights, `.safetensors`, `.bin` blobs, or build artifacts (`>5 MB` files are blocked by CI).
3. **Zero-spill CUDA discipline:**
   - New or modified `.cuh` kernels should compile cleanly under `nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a --ptxas-options=-v` with **0 register spills** wherever possible.
4. **Tests:**
   - CPU host tests (`make host && ./build/test_suffix_automaton`) run automatically in GitHub Actions.
   - GPU tests (`make test_spec_tree`, `benchmarks/test_parity.py`, `benchmarks/test_agentic_kv_cache.py`) are verified on hardware before merge.
