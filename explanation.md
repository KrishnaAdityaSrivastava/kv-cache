# Block-Level KV Cache Experiment: Architecture & Mechanics

This document provides a comprehensive technical explanation of the refactored **Block-Level KV Cache Experiment** notebook (`notebook.ipynb`). The project investigates how block-aligned key-value (KV) caching and attention-guided selective reuse can drastically accelerate autoregressive language model inference when prompts undergo mid-sequence edits.

---

## 1. Core Concepts & Motivation

When interacting with LLMs in long-form conversations or iterative editing environments, users frequently modify earlier parts of a prompt or document. 

* **Naive Recomputation:** Re-running the model over the entire modified prompt from scratch has $O(N)$ computational complexity relative to sequence length $N$, leading to redundant prefill latency.
* **Exact Prefix Reuse:** If an edit occurs at position $E$, all tokens before the edit ($[0, E-1]$) remain identical. Their key-value representations in self-attention layers are mathematically independent of tokens at or after $E$ (due to causal attention masking). Therefore, the KV cache for the common prefix can be reused verbatim.
* **Block-Alignment:** To manage and lookup cached representations efficiently without maintaining per-token pointers, KV tensors are sliced into fixed-size **blocks** (e.g., `BLOCK_SIZE = 16` tokens).

---

## 2. Architecture & Implementation Modules

The refactored notebook is organized into clear, self-contained sections:

### A. Environment & Configuration (`Cell 1`)
- **Model:** `gpt2` (or configurable causal LM).
- **Block Size:** 16 tokens per cache block.
- **Tolerances:** `ATOL = 5e-4`, `RTOL = 5e-4` for numerical equivalence checks.

### B. Core Data Structures & Cache Manager (`Cell 3`)
- **`KVBlock` dataclass:** Encapsulates a block of KV tensors across all layers, tracking token ID boundaries, layer-wise `(key, value)` tensor slices, and reference counts.
- **`PrefixHasher`:** Computes robust SHA-256 hashes combining the model ID, model config JSON, and token ID byte arrays. This guarantees that cache hits only occur when both model architecture and prefix tokens are identical.
- **`KVCacheManager`:** Manages storage, block lookup, reconstruction (`torch.cat` across blocks), and memory tracking.

### C. Incremental Execution Helpers (`Cell 4`)
- **`normalize_cache`:** Normalizes different HuggingFace cache formats (legacy tuples vs. `DynamicCache` / modern layer objects) into a uniform tuple of `(key, value)` tensors.
- **`find_common_prefix` / `find_reusable_prefix`:** Identifies the longest matching prefix between original and modified token IDs, rounding down to the nearest completed block boundary.
- **`incremental_forward`:** Bypasses prefill for the reused prefix by passing `past_key_values` and running inference only on the modified suffix tokens (`modified_ids[:, reusable_length:]`).

---

## 3. Experimental Workflows

### Part 1 & 2: Attention Extraction & KV Change Prediction (`Cells 9–12`)
- **Attention Capture:** Runs a forward pass with `output_attentions=True` to extract raw attention weights: $\text{shape} = (L, H, N, N)$.
- **Block Dependency Aggregation:** Averages attention heads and aggregates token-level attention into a block-to-block dependency matrix $(L, N_\text{blocks}, N_\text{blocks})$. This quantifies how much queries after an edit position attend to tokens inside each preceding block.
- **Spearman Correlation:** Demonstrates that pre-edit attention weights strongly correlate with actual post-edit KV changes (measured via L2 norm differences), proving that attention scores successfully predict which blocks remain invariant.

### Part 3: Selective Reuse Strategies (`Cells 13–15`)
Implements four distinct execution strategies:
1. **Full Recomputation:** Recomputes all tokens (baseline).
2. **Exact Prefix Reuse:** Reuses all complete blocks before the edit position.
3. **Conservative Selective Reuse:** Reuses pre-edit blocks plus downstream blocks whose mean attention dependency on the edited block falls below a strict threshold ($\tau = 0.005$).
4. **Aggressive Selective Reuse:** Reuses blocks with a looser threshold ($\tau = 0.05$), trading off slight logit divergence for maximum speedup.

### Part 4: Comprehensive Benchmark Suite (`Cells 16–17`)
Executes systematic evaluations across multiple edit positions (e.g., indices 64, 128, 192), verifying:
- **Numerical Correctness:** Asserts that Max Logit Difference and MAE remain well within strict tolerances ($< 10^{-2}$).
- **Top-1 Agreement:** Verifies 100% token prediction agreement for exact and conservative reuse modes.
- **Latency & Speedup:** Reports execution time reductions and latency speedups on GPU/CPU.

---

## Summary of Refactoring Improvements
1. **Eliminated Code Duplication:** Removed redundant fallback definitions of `normalize_cache`, `KVCacheManager`, and attention helpers across cells.
2. **Clean Modularity:** Separated configuration, data structures, incremental utilities, canonical experiments, attention analytics, and benchmarks into logical sequential cells.
3. **Robust Verification:** Maintained strict assertion checks guaranteeing bit-for-bit / numerical equivalence between full recomputation and incremental prefix reuse.
