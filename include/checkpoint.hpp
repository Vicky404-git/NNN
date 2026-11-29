#pragma once
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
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
constexpr uint32_t FORMAT_VERSION = 1;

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
    write_tensor(out, core.rms2_gamma);
    write_tensor(out, core.Wq);
    write_tensor(out, core.Wk);
    write_tensor(out, core.Wv);

    BitTensor W1_bit = core.use_prequantized_ffn ? core.prequant_W1_bit : BitTensor::from_float(core.W1_fp32);
    BitTensor W2_bit = core.use_prequantized_ffn ? core.prequant_W2_bit : BitTensor::from_float(core.W2_fp32);
    write_bittensor(out, W1_bit);
    write_bittensor(out, W2_bit);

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

    if (ver != FORMAT_VERSION) {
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
    model.core.rms2_gamma = read_tensor(in);
    model.core.Wq = read_tensor(in);
    model.core.Wk = read_tensor(in);
    model.core.Wv = read_tensor(in);

    model.core.prequant_W1_bit = read_bittensor(in);
    model.core.prequant_W2_bit = read_bittensor(in);
    model.core.use_prequantized_ffn = true;

    // Populate FP32 shadow weights in case C++ fine-tuning is resumed later
    auto dequant = [](const BitTensor& B) {
        Tensor W(B.rows, B.cols);
        for (int r = 0; r < B.rows; ++r)
            for (int c = 0; c < B.cols; ++c)
                W.at(r, c) = static_cast<float>(B.get_trit(r, c)) * B.scale;
        return W;
    };
    model.core.W1_fp32 = dequant(model.core.prequant_W1_bit);
    model.core.W2_fp32 = dequant(model.core.prequant_W2_bit);

    if (!in.good()) {
        throw std::runtime_error("Corrupted or truncated .nnn checkpoint: " + path);
    }
    return model;
}

} // namespace ckpt
