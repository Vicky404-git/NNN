#pragma once
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "bitlinear.hpp"
#include "bitnet.hpp"
#include "core.hpp"
#include "tensor.hpp"
#include "tokenizer.hpp"

struct NNNCheckpoint {
    BPETokenizer tok;
    Tensor W_tok;
    Tensor W_head;
    Tensor b_head;
    NNNCore core;

    NNNCheckpoint(int d_model = 16, int hidden_dim = 32)
        : core(d_model, hidden_dim) {}
};

namespace ckpt {

constexpr char MAGIC[8] = {'N', 'N', 'N', '1', '\0', '\0', '\0', '\0'};
constexpr uint32_t FORMAT_VERSION = 2;

inline void write_tensor(std::ofstream& out, const Tensor& T) {
    int32_t r = T.rows;
    int32_t c = T.cols;
    out.write(reinterpret_cast<const char*>(&r), sizeof(r));
    out.write(reinterpret_cast<const char*>(&c), sizeof(c));
    if (!T.data.empty()) {
        out.write(reinterpret_cast<const char*>(T.data.data()), T.data.size() * sizeof(float));
    }
}

inline Tensor read_tensor(std::ifstream& in) {
    int32_t r = 0, c = 0;
    in.read(reinterpret_cast<char*>(&r), sizeof(r));
    in.read(reinterpret_cast<char*>(&c), sizeof(c));
    Tensor T(r, c);
    if (!T.data.empty()) {
        in.read(reinterpret_cast<char*>(T.data.data()), T.data.size() * sizeof(float));
    }
    return T;
}

inline void write_bittensor(std::ofstream& out, const BitTensor& B) {
    int32_t r = B.rows;
    int32_t c = B.cols;
    uint32_t n_bytes = static_cast<uint32_t>(B.packed.size());
    out.write(reinterpret_cast<const char*>(&r), sizeof(r));
    out.write(reinterpret_cast<const char*>(&c), sizeof(c));
    out.write(reinterpret_cast<const char*>(&B.scale), sizeof(B.scale));
    out.write(reinterpret_cast<const char*>(&n_bytes), sizeof(n_bytes));
    if (n_bytes > 0) {
        out.write(reinterpret_cast<const char*>(B.packed.data()), n_bytes);
    }
}

inline BitTensor read_bittensor(std::ifstream& in) {
    int32_t r = 0, c = 0;
    float scale = 1.0f;
    uint32_t n_bytes = 0;
    in.read(reinterpret_cast<char*>(&r), sizeof(r));
    in.read(reinterpret_cast<char*>(&c), sizeof(c));
    in.read(reinterpret_cast<char*>(&scale), sizeof(scale));
    in.read(reinterpret_cast<char*>(&n_bytes), sizeof(n_bytes));
    BitTensor B(r, c);
    B.scale = scale;
    B.packed.resize(n_bytes);
    if (n_bytes > 0) {
        in.read(reinterpret_cast<char*>(B.packed.data()), n_bytes);
    }
    return B;
}

inline void write_bitlinear(std::ofstream& out, const BitLinear& layer) {
    write_tensor(out, layer.norm_gamma);
    BitTensor packed = layer.use_prequantized ? layer.W_bit : BitTensor::from_float(layer.W_fp32);
    write_bittensor(out, packed);
}

inline void read_bitlinear(std::ifstream& in, BitLinear& layer) {
    layer.norm_gamma = read_tensor(in);
    layer.W_bit = read_bittensor(in);
    layer.use_prequantized = true;
    layer.W_fp32 = layer.dequantize_weights();
}

inline bool save(
    const std::string& path,
    const BPETokenizer& tok,
    const Tensor& W_tok,
    const Tensor& W_head,
    const Tensor& b_head,
    const NNNCore& core) {

    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) return false;

    out.write(MAGIC, sizeof(MAGIC));
    uint32_t ver = FORMAT_VERSION;
    uint32_t vocab_size = static_cast<uint32_t>(tok.vocab.size());
    uint32_t d_model = static_cast<uint32_t>(core.d_model);
    uint32_t hidden_dim = static_cast<uint32_t>(core.hidden_dim);
    uint32_t n_merges = static_cast<uint32_t>(tok.merges.size());

    out.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
    out.write(reinterpret_cast<const char*>(&vocab_size), sizeof(vocab_size));
    out.write(reinterpret_cast<const char*>(&d_model), sizeof(d_model));
    out.write(reinterpret_cast<const char*>(&hidden_dim), sizeof(hidden_dim));
    out.write(reinterpret_cast<const char*>(&n_merges), sizeof(n_merges));

    for (const auto& m : tok.merges) {
        out.write(reinterpret_cast<const char*>(&m.left), sizeof(uint32_t));
        out.write(reinterpret_cast<const char*>(&m.right), sizeof(uint32_t));
        out.write(reinterpret_cast<const char*>(&m.new_id), sizeof(uint32_t));
    }

    write_tensor(out, W_tok);
    write_tensor(out, W_head);
    write_tensor(out, b_head);
    write_tensor(out, core.rms1_gamma);

    write_bitlinear(out, core.attn_q);
    write_bitlinear(out, core.attn_k);
    write_bitlinear(out, core.attn_v);
    write_bitlinear(out, core.ffn_w1);
    write_bitlinear(out, core.ffn_w2);

    return out.good();
}

inline NNNCheckpoint load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open checkpoint: " + path);
    }

    char magic[8] = {};
    in.read(magic, sizeof(magic));
    if (std::memcmp(magic, MAGIC, sizeof(MAGIC)) != 0) {
        throw std::runtime_error("Invalid .nnn file magic header: " + path);
    }

    uint32_t ver = 0, vocab_size = 0, d_model = 0, hidden_dim = 0, n_merges = 0;
    in.read(reinterpret_cast<char*>(&ver), sizeof(ver));
    in.read(reinterpret_cast<char*>(&vocab_size), sizeof(vocab_size));
    in.read(reinterpret_cast<char*>(&d_model), sizeof(d_model));
    in.read(reinterpret_cast<char*>(&hidden_dim), sizeof(hidden_dim));
    in.read(reinterpret_cast<char*>(&n_merges), sizeof(n_merges));

    if (ver != 1 && ver != FORMAT_VERSION) {
        throw std::runtime_error("Unsupported .nnn checkpoint version");
    }

    NNNCheckpoint model(static_cast<int>(d_model), static_cast<int>(hidden_dim));
    model.tok.merges.reserve(n_merges);
    for (uint32_t i = 0; i < n_merges; ++i) {
        MergeRule m{};
        in.read(reinterpret_cast<char*>(&m.left), sizeof(uint32_t));
        in.read(reinterpret_cast<char*>(&m.right), sizeof(uint32_t));
        in.read(reinterpret_cast<char*>(&m.new_id), sizeof(uint32_t));
        model.tok.merges.push_back(m);

        std::vector<uint8_t> merged = model.tok.vocab[m.left];
        merged.insert(merged.end(), model.tok.vocab[m.right].begin(), model.tok.vocab[m.right].end());
        model.tok.vocab.push_back(std::move(merged));
    }

    model.W_tok = read_tensor(in);
    model.W_head = read_tensor(in);
    model.b_head = read_tensor(in);
    model.core.rms1_gamma = read_tensor(in);

    if (ver == 1) {
        model.core.ffn_w1.norm_gamma = read_tensor(in);
        model.core.attn_q.W_fp32 = read_tensor(in);
        model.core.attn_k.W_fp32 = read_tensor(in);
        model.core.attn_v.W_fp32 = read_tensor(in);

        // train_export.py trains Wq/Wk/Wv in FP32 and omits SubLN before W2
        model.core.attn_q.quantize = false;
        model.core.attn_k.quantize = false;
        model.core.attn_v.quantize = false;
        model.core.ffn_w2.use_subln = false;
        model.core.ffn_w1.quantize_act = false;
        model.core.ffn_w2.quantize_act = false;

        model.core.ffn_w1.W_bit = read_bittensor(in);
        model.core.ffn_w2.W_bit = read_bittensor(in);
        model.core.ffn_w1.use_prequantized = true;
        model.core.ffn_w2.use_prequantized = true;
        model.core.ffn_w1.W_fp32 = model.core.ffn_w1.dequantize_weights();
        model.core.ffn_w2.W_fp32 = model.core.ffn_w2.dequantize_weights();
        
    } else {
        read_bitlinear(in, model.core.attn_q);
        read_bitlinear(in, model.core.attn_k);
        read_bitlinear(in, model.core.attn_v);
        read_bitlinear(in, model.core.ffn_w1);
        read_bitlinear(in, model.core.ffn_w2);
    }

    model.core.Wv = model.core.attn_v.W_fp32;
    model.core.cache_W1_bit = model.core.ffn_w1.W_bit;
    model.core.cache_W2_bit = model.core.ffn_w2.W_bit;

    if (!in.good()) {
        throw std::runtime_error("Corrupted or truncated .nnn checkpoint: " + path);
    }
    return model;
}

} // namespace ckpt
