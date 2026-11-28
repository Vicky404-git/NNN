# NNN — No Neurvana November (Neurvana Core)

> **Neur**al + Nir**vana** — A zero-dependency, 1.58-bit ternary neural network engine, byte-level BPE tokenizer, and terminal circuit visualizer written from scratch in C++17.

## Overview

**Neurvana** is built from first principles without external ML frameworks (`PyTorch`, `Eigen`, or `OpenBLAS`). Its core backbone (`NNNCore`) operates strictly on modality-agnostic `(seq_len × d_model)` tensors—serving as a single root architecture across text, vision patches, audio frames, and structured signals.

### Key Engineering Highlights
- **Cache-Aligned Tensor Engine (`tensor.hpp`):** Flat 1D row-major `float` storage with `i-k-j` loop ordering for sequential L1/L2 cache access and AVX2 SIMD auto-vectorization (**13.54× speedup** / `22.38 GFLOPS` vs. `vector<vector<T>>` `i-j-k` on `512×512` GEMM).
- **2-Bit Ternary Quantization (`bitnet.hpp`):** Implements BitNet AbsMean quantization (`{-1, 0, +1}`), bit-packing 4 weights per `uint8_t` byte (**~15× memory reduction**) and replacing floating-point multiplications with pure addition/subtraction.
- **Bit-Packed Byte-Level BPE (`tokenizer.hpp`):** Trains subword merges over raw UTF-8 bytes (`0–255`) by packing adjacent `uint32_t` token pairs into `uint64_t` integer keys (`(left << 32) | right`), eliminating string allocations during training.
- **Universal Core Backbone (`core.hpp`):** Combines Causal Self-Attention with a BitNet ternary Feed-Forward Network trained via analytical backpropagation and the **Straight-Through Estimator (STE)**.
- **Terminal Node Inspector (`viz.hpp`):** Renders real-time neuron activation intensities, causal attention heatmaps, top-k output probability bars, and `{-1, 0, +1}` weight sparsity directly in the terminal.

## Project Structure

```text
NNN/
├── include/
│   ├── bitnet.hpp       # 2-bit packed ternary weights & multiplication-free bit_matmul
│   ├── core.hpp         # Causal Self-Attention + BitNet FFN with STE backpropagation
│   ├── tensor.hpp       # Contiguous float tensor ops (matmul, transpose, ReLU, Softmax)
│   ├── tokenizer.hpp    # Byte-level BPE tokenizer with uint64_t pair counting
│   └── viz.hpp          # ANSI/Unicode terminal visualizer for nodes, attention & circuits
├── src/
│   └── main.cpp         # Text encoder, training loop & autoregressive next-token generator
├── scratch/
│   ├── arr_mul.cpp      # Initial 2D matrix multiplication baseline
│   └── bench.cpp        # 512x512 matrix multiplication benchmark
├── Makefile
└── README.md
```
## Build & Run

Requires g++ with C++17 support (-O3 -march=native).
```bash
# Build and run Neurvana (training + autoregressive generation + live node inspector)
make run

# Run the 512x512 cache-locality & SIMD benchmark
make bench
```

# Roadmap

- [x] Byte-level BPE tokenizer with `uint64_t` pair packing (`tokenizer.hpp`)
- [x] Cache-friendly contiguous float tensor engine (`tensor.hpp`)
- [x] 2-bit packed `{-1, 0, +1}` ternary weights and multiplication-free `bit_matmul` (`bitnet.hpp`)
- [x] Causal Self-Attention with Straight-Through Estimator (STE) training loop (`core.hpp`)
- [x] Terminal-based node, attention, and ternary circuit visualizer (`viz.hpp`)
- [ ] Replace learned positional embeddings with RoPE (Rotary Position Embeddings)
- [ ] Binary `.nnn` checkpoint serialization (save/load trained BPE rules and packed `BitTensor` weights)
- [ ] Multimodal input encoders:
  - [ ] Vision patch embeddings (`vision.hpp`)
  - [ ] Audio frame embeddings (`audio.hpp`)

