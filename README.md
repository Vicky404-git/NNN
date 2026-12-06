# Neurvana (NNN)

**Neurvana — Neurvana Neural Network.**

> **Neur**al + Nir**vana** — inspired by neural networks, Nirvana (the band), and the idea of building something from the ground up. With a playful nod to No Nut November.

A lightweight neural-network foundation focused on efficient computation, quantization, CPU execution, and transparent model inspection.

NNN is designed to become a reusable foundation for building specialized neural-network systems. Instead of forcing every architecture and modality into one repository, the goal is to provide shared infrastructure that other projects can build on.

The current implementation is a C++17 inference runtime paired with a Python/PyTorch training and checkpoint-export pipeline. It uses a single-block causal Transformer-style language model (`NNNCore`) as its current end-to-end development baseline.

```text
data/*.txt
    │
    ▼
┌──────────────────────┐
│   Python / PyTorch   │
│                      │
│ BPE + STE Training   │
└──────────┬───────────┘
           │
           ▼
      model.nnn
   Binary Checkpoint
           │
           ▼
┌──────────────────────┐
│    C++17 Runtime     │
│                      │
│   CPU Inference      │
│   Ternary Weights    │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│   Visualization      │
│                      │
│ Circuit Graphs       │
│ Attention Traces     │
└──────────────────────┘
```

---

## Architecture & Quantization

### 1. Flat C++17 Tensor Engine

The current implementation in `include/` provides:

- Contiguous row-major 2D tensor storage.
- Cache-friendly `i-k-j` matrix multiplication.
- Tensor addition and transpose.
- RMSNorm and its backward pass.
- Softmax and ReLU.
- Rotary Position Embeddings (RoPE).
- Causal self-attention.
- Top-k sampling.
- Analytical backward passes and gradient updates.

The runtime is built using the C++ standard library without external C++ ML framework dependencies.

### 2. 2-Bit Packed Ternary Weights

NNN uses ternary weights:

\[
W_q \in \{-1,0,+1\}
\]

Weights are quantized using AbsMean scaling:

\[
\gamma = \frac{1}{N}\sum_{i=1}^{N}|W_i|
\]

The ternary representation is:

| Value | Encoding |
|---|---|
| 0 | `00` |
| +1 | `01` |
| -1 | `10` |

Four weights are packed into one byte.

```text
1 byte = 4 ternary weights

Example:
  +1,  0, -1, +1

  01 00 10 01
```

A ternary alphabet has approximately 1.585 bits of theoretical information content per weight, but the physical representation uses **2 bits per weight**.

This provides up to 16× lower raw weight storage compared with FP32, excluding scale metadata and byte padding.

The C++ implementation performs ternary weight accumulation using additions and subtractions instead of floating-point weight multiplications.

### 3. BitLinear

`include/bitlinear.hpp` implements the BitLinear layer.

Current features include:

- Ternary weight quantization.
- Packed ternary weight storage.
- Optional SubLN (RMSNorm).
- Per-token INT8 absmax activation quantization.
- Straight-Through Estimator (STE)-compatible gradient infrastructure.
- Forward and backward operations.

### 4. Current Neural Core

`include/core.hpp` implements the current `NNNCore` architecture.

It consists of:

- Pre-RMSNorm.
- Q/K/V projections.
- Rotary Position Embeddings.
- Causal self-attention.
- Residual connections.
- BitLinear feed-forward layers.
- ReLU activation.

This is currently a single-block causal Transformer-style model.

It serves as a working baseline for developing and testing NNN's shared infrastructure. It is not intended to dictate the architecture of every future NNN-based project.

### 5. Cross-Language Checkpoints

The training and inference pipeline is split between Python and C++.

```text
Python / PyTorch
       │
       ▼
  Model Training
       │
       ▼
  .nnn Export
       │
       ▼
  C++ Checkpoint Loader
       │
       ▼
  CPU Inference
```

The checkpoint implementation supports:

- Versioned binary checkpoints.
- Tensor shape validation.
- Vocabulary and BPE merge validation.
- Packed ternary weights.
- Truncated checkpoint rejection.
- Corrupted merge-rule rejection.
- Unexpected trailing-byte rejection.

Python/C++ logit parity is covered by an integration test. Successful parity should be considered verified only when that test completes successfully.

### 6. Glass-Box Visualization

The `viz/` directory provides browser-based model inspection.

Current visualization features include:

- Interactive layer and circuit graphs.
- Ternary weight inspection.
- Positive, negative, and zero weight filtering.
- Attention heatmap generation.
- Per-step SVG attention traces.
- Browser-based graph inspection.

The goal is to make model execution easier to inspect rather than treating the network as a black box.

---

## Repository Structure

```text
NNN/
│
├── include/
│   ├── tensor.hpp
│   ├── bitnet.hpp
│   ├── bitlinear.hpp
│   ├── core.hpp
│   ├── checkpoint.hpp
│   ├── tokenizer.hpp
│   ├── viz.hpp
│   └── nv_viz.hpp
│
├── src/
│   └── main.cpp
│
├── scripts/
│   └── train_export.py
│
├── tests/
│   ├── test_nnn.cpp
│   └── test_python_export.py
│
├── scratch/
│   └── bench.cpp
│
├── viz/
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   └── traces/
│
├── data/
│   └── poem.txt
│
├── Makefile
└── README.md
```

### Important Files

| File | Responsibility |
|---|---|
| `tensor.hpp` | Tensor storage and numerical operations |
| `bitnet.hpp` | Packed ternary tensors and ternary matrix operations |
| `bitlinear.hpp` | Quantized linear layer and gradients |
| `core.hpp` | Current Transformer-style neural core |
| `checkpoint.hpp` | `.nnn` checkpoint serialization and loading |
| `tokenizer.hpp` | Byte-level BPE tokenizer |
| `viz.hpp` | Terminal and browser graph visualization |
| `nv_viz.hpp` | SVG attention trace generation |
| `main.cpp` | C++ inference CLI |
| `train_export.py` | PyTorch training and checkpoint exporter |
| `test_nnn.cpp` | C++ unit and numerical tests |
| `test_python_export.py` | Python/C++ integration tests |

---

## Quickstart

### Requirements

- C++17-compatible compiler (`g++` or `clang++`).
- Python 3.
- `uv` for the provided Python commands.
- PyTorch and NumPy for training and integration tests.
- Make.

No external C++ machine-learning libraries are required.

### 1. Clone the Repository

```bash
git clone https://github.com/Vicky404-git/NNN.git
cd NNN
```

### 2. Build C++ Binaries

```bash
make
```

This builds:

```text
build/neurvana
build/test_nnn
```

To compile with Clang:

```bash
make clean
make CXX=clang++
```

### 3. Train and Export a Model

Place a text corpus in `data/`, for example `data/poem.txt`.

Run:

```bash
uv run --with torch --with numpy scripts/train_export.py \
  --data data/poem.txt \
  --out build/poem.nnn \
  --merges 24 \
  --d-model 32 \
  --hidden 64 \
  --steps 400 \
  --lr 5e-3 \
  --val-split 0.0
```

The training pipeline:

1. Loads the text corpus.
2. Splits training and validation text when configured.
3. Trains byte-level BPE merge rules on the training split.
4. Initializes the language model.
5. Trains using PyTorch and STE-compatible ternary weight quantization.
6. Exports the model into a binary `.nnn` checkpoint.

### 4. Run Inference

```bash
./build/neurvana \
  --load build/poem.nnn \
  --prompt "Thy soul know'st not" \
  --temp 0 \
  --steps 24
```

To disable automatic browser opening:

```bash
./build/neurvana \
  --load build/poem.nnn \
  --prompt "Hello" \
  --no-browser
```

The runtime can still generate visualization data without automatically opening the browser.

### 5. Run Tests

```bash
make test
```

This runs the Python/C++ integration test and the C++ unit and gradient test suite.

The Python integration test requires `uv`, PyTorch, and NumPy. The existing CI workflow must install `uv` before invoking the test target.

### 6. Run Benchmarks

```bash
make bench
```

The benchmark implementation is experimental. Results depend on CPU architecture, compiler, compiler flags, matrix dimensions, and runtime conditions.

---

## Training Options

The training script accepts the following arguments:

| Argument | Default | Description |
|---|---:|---|
| `--data` | Required | Path to the training text corpus |
| `--out` | `build/model.nnn` | Output checkpoint path |
| `--merges` | `256` | Maximum BPE merges |
| `--d-model` | `64` | Model embedding dimension |
| `--hidden` | `128` | Feed-forward hidden dimension |
| `--seq-len` | `64` | Training sequence length |
| `--batch-size` | `32` | Training batch size |
| `--steps` | `1500` | Number of training steps |
| `--lr` | `3e-3` | Learning rate |
| `--val-split` | `0.1` | Fraction of raw text held out for validation |
| `--seed` | `42` | Random seed |

---

## CLI Reference

The C++ executable is `build/neurvana`.

| Flag | Default | Description |
|---|---|---|
| `--load <path>` | `build/poem.nnn` | Checkpoint path |
| `--prompt <text>` | Built-in prompt | Input text |
| `--token-ids <csv>` | — | Comma-separated token IDs |
| `--dump-logits <path>` | — | Write FP32 `[T, vocab]` logits to a binary file and exit |
| `--temp <float>` | `0.0` | Sampling temperature; zero selects greedy argmax |
| `--top-k <int>` | `4` | Top-k candidate cutoff |
| `--steps <int>` | `14` | Number of autoregressive tokens to generate |
| `--ctx <int>` | `64` | Sliding context window |
| `--no-browser` | `false` | Disable automatic browser opening |

---

## `.nnn` Binary Format

The `.nnn` format is the current binary interchange format for the implemented model.

### Header

The header contains:

| Field | Type |
|---|---|
| Magic | 8 bytes (`NNN1\0\0\0\0`) |
| Version | `uint32` |
| Vocabulary size | `uint32` |
| Model dimension | `uint32` |
| Hidden dimension | `uint32` |
| Number of BPE merges | `uint32` |

The header is followed by:

1. BPE merge table.
2. Token embeddings.
3. Output projection.
4. Output bias.
5. First RMSNorm parameters.
6. Transformer weights.

### Version 1

The Python exporter produces version 1 checkpoints.

They contain:

- Second RMSNorm parameters.
- FP32 Q/K/V projection weights.
- Packed ternary feed-forward W1/W2 weights.

### Version 2

The C++ serializer produces version 2 checkpoints.

They contain:

- All five BitLinear projections.
- SubLN normalization parameters.
- Packed ternary weights and associated layer metadata.

### Portability

The Python exporter writes explicit little-endian fields.

The C++ serializer currently writes native-endian bytes. This means cross-platform portability is not guaranteed on big-endian systems.

Explicit endian conversion should be implemented before treating `.nnn` files as universally portable.

The current checkpoint layout is tied to the existing model architecture. A future generic model format may require tensor tables, metadata, and architecture descriptors.

---

## NNN Ecosystem

NNN is intended to serve as a shared foundation for separate specialized AI projects.

The goal is to keep the root engine focused on reusable infrastructure while each specialized repository owns its own architecture, preprocessing, training pipeline, datasets, evaluation, and task-specific logic.

```text
                    NEURVANA (NNN)
                 Neural Networks Nexus
                           │
          ┌────────────────┼────────────────┐
          │                │                │
          ▼                ▼                ▼
       Audio            Vision            LLM / SLM
          │                │                │
      ASR / TTS       Recognition        Language Models
      Diarization     CNNs               Fine-tuning
      Voice Models    Image Models       Personalities
          │                │                │
          └────────────────┼────────────────┘
                           │
                           ▼
                         Video
                           │
                   Video Understanding
                   Temporal Processing
```

### Planned Specialized Projects

| Project | Intended Responsibility |
|---|---|
| Audio | Speech recognition, TTS, speaker recognition, diarization, voice models |
| Computer Vision | Image recognition, image understanding, CNNs, visual models |
| LLM / SLM | Language models, training, fine-tuning, custom model personalities |
| Video | Video understanding, recognition, and temporal processing |

These are planned directions, not features currently implemented in this repository.

### What Belongs in NNN?

**Shared engine responsibilities:**

- Tensor and memory infrastructure.
- Reusable mathematical operations.
- CPU execution kernels.
- Quantization and packed tensor utilities.
- Runtime and model-loading interfaces.
- Checkpoint primitives.
- Cross-language interoperability.

**Specialized repository responsibilities:**

- Model architectures.
- Tokenizers and modality-specific preprocessing.
- Audio, image, and video processing pipelines.
- Datasets and data preparation.
- Training recipes.
- Evaluation and task-specific logic.

Not every architecture needs the same operations. CNNs do not need causal attention, audio systems do not inherently need BPE tokenization, and language models do not inherently need convolutional layers.

NNN should provide reusable building blocks without forcing one architecture onto every project.

---

## Roadmap

### Current Foundation

- [x] Flat 2D tensor storage.
- [x] Matrix multiplication and numerical primitives.
- [x] RMSNorm and RoPE.
- [x] Causal self-attention.
- [x] Packed ternary weight representation.
- [x] BitLinear implementation.
- [x] Analytical gradient infrastructure.
- [x] Python/PyTorch training pipeline.
- [x] Binary checkpoint export and loading.
- [x] Checkpoint validation.
- [x] C++ inference CLI.
- [x] Terminal and browser visualization.
- [x] SVG attention traces.

### Engine Development

- [ ] Separate model-independent engine infrastructure from the current language-model implementation.
- [ ] Develop more general tensor shape and memory abstractions.
- [ ] Establish reusable operation and kernel interfaces.
- [ ] Improve CPU execution through measured optimization.
- [ ] Implement packed ternary lookup-table or SIMD kernels.
- [ ] Improve checkpoint portability.
- [ ] Develop extensible checkpoint metadata and model descriptors.
- [ ] Stabilize the C++ runtime API.
- [ ] Explore a minimal C ABI (`nnn.h`) for C, Python ctypes, and other language integrations.

### Model Development

- [ ] Support multi-layer model configurations.
- [ ] Establish repeatable validation and perplexity benchmarks.
- [ ] Measure quality and performance across quantization configurations.
- [ ] Improve training and inference parity testing.

### Ecosystem Development

- [ ] Establish reusable interfaces for external model repositories.
- [ ] Develop specialized projects that consume NNN's shared infrastructure.
- [ ] Support different model architectures without imposing one universal backbone.

---

## Design Philosophy

NNN is the foundation, not the architecture.

The goal is not to build one giant model that does everything. The goal is to build reusable infrastructure that makes building different neural networks easier.

Keep the core efficient. Keep specialized systems independent. Share what is genuinely reusable.

**Build the foundation once. Build specialized intelligence on top of it.**

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
