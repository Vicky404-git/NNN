# NNN — No Neurvana November (Neurvana Core)

> **Neur**al + Nir**vana** — A zero-dependency, 1.58-bit ternary neural network engine, byte-level BPE tokenizer, RoPE attention core, and interactive circuit visualizer written from scratch in C++17.

## Overview

**Neurvana** is built from first principles without external ML frameworks (`PyTorch`, `Eigen`, or `OpenBLAS`). Its core backbone (`NNNCore`) operates strictly on modality-agnostic `(seq_len × d_model)` tensors—serving as a single root architecture across text, vision patches, audio frames, and structured signals.

### Key Engineering Highlights
- **Cache-Aligned Tensor Engine (`tensor.hpp`):** Flat 1D row-major `float` storage with `i-k-j` loop ordering for sequential L1/L2 cache access and AVX2 SIMD auto-vectorization (**13.54× speedup** / `22.38 GFLOPS` vs. `vector<vector<T>>` `i-j-k` on `512×512` GEMM).
- **2-Bit Ternary Quantization (`bitnet.hpp`):** Implements BitNet AbsMean quantization (`{-1, 0, +1}`), bit-packing 4 weights per `uint8_t` byte (**~15× memory reduction**) and replacing floating-point multiplications with pure addition/subtraction.
- **Bit-Packed Byte-Level BPE (`tokenizer.hpp`):** Trains subword merges over raw UTF-8 bytes (`0–255`) by packing adjacent `uint32_t` token pairs into `uint64_t` integer keys (`(left << 32) | right`), eliminating string allocations during training.
- **RoPE + Ternary Core Backbone (`core.hpp`):** Combines Causal Self-Attention with **Rotary Position Embeddings (RoPE)** and a BitNet ternary Feed-Forward Network trained via analytical backpropagation (inverse RoPE rotation + **Straight-Through Estimator**).
- **Terminal & Browser Circuit Visualizers (`viz.hpp`, `viz/`):** Renders real-time neuron activation bars, causal attention heatmaps, and `{-1, 0, +1}` weight sparsity in the terminal, and exports `viz/graph_data.js` for an interactive HTML5 Canvas node-and-branch topology inspector (`viz/index.html`).
- **Automated Verification (`tests/test_nnn.cpp`):** 122 unit and gradient assertions verifying GEMM accuracy, 2-bit trit packing across byte boundaries, UTF-8 BPE round-trips, causal future-mask isolation, RoPE relative-distance invariance, and central finite-difference gradients (`dWq`, `dWv`, `dX0`).

## Project Structure

```text
NNN/
├── include/
│   ├── bitnet.hpp       # 2-bit packed ternary weights & multiplication-free bit_matmul
│   ├── core.hpp         # RoPE Causal Self-Attention + BitNet FFN with STE backpropagation
│   ├── tensor.hpp       # Contiguous float tensor ops (matmul, transpose, ReLU, Softmax)
│   ├── tokenizer.hpp    # Byte-level BPE tokenizer with uint64_t pair counting
│   └── viz.hpp          # Terminal node/attention inspector & web graph JSON/JS exporter
├── src/
│   └── main.cpp         # Text encoder, training loop & autoregressive next-token generator
├── tests/
│   └── test_nnn.cpp     # 122 unit, causality & finite-difference gradient tests
├── viz/
│   ├── index.html       # Interactive circuit topology UI
│   ├── style.css        # Dark telemetry theme & inspector layout
│   └── app.js           # HTML5 Canvas pan/zoom renderer & node branch isolator
├── scratch/
│   ├── arr_mul.cpp      # Initial 2D matrix multiplication baseline
│   └── bench.cpp        # 512x512 matrix multiplication benchmark
├── Makefile
└── README.md
```

## Build & Run

Requires g++ with C++17 support (-O3 -march=native).
```bash
# Run all 122 unit, causality, and analytical-vs-numerical gradient tests
make test

# Train Neurvana, run autoregressive generation, and export viz/graph_data.js
make run

# Open the interactive circuit topology visualizer in your browser
xdg-open viz/index.html

# Run the 512x512 cache-locality & SIMD benchmark
make bench
```

# Roadmap

- [x] Byte-level BPE tokenizer with `uint64_t` pair packing (`tokenizer.hpp`)
- [x] Cache-friendly contiguous float tensor engine (`tensor.hpp`)
- [x] 2-bit packed `{-1, 0, +1}` ternary weights and multiplication-free `bit_matmul` (`bitnet.hpp`)
- [x] Causal Self-Attention with Straight-Through Estimator (STE) training loop (`core.hpp`)
- [x] Terminal-based node, attention, and ternary circuit visualizer (`viz.hpp`)
- [x] Replace learned positional embeddings with RoPE (Rotary Position Embeddings) (core.hpp)
- [ ] RMSNorm, multi-head RoPE attention, and stacked NNNCore blocks
- [ ] Binary `.nnn` checkpoint serialization (save/load trained BPE rules and packed `BitTensor` weights)
- [ ] Multimodal input encoders:
  - [ ] Vision patch embeddings (`vision.hpp`)
  - [ ] Audio frame embeddings (`audio.hpp`)

