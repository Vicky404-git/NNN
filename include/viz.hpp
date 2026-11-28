#pragma once
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include "bitnet.hpp"
#include "core.hpp"
#include "tensor.hpp"
#include "tokenizer.hpp"

namespace viz {

// ANSI color helpers for terminal rendering
inline const char* RESET  = "\033[0m";
inline const char* DIM    = "\033[90m";
inline const char* CYAN   = "\033[36m";
inline const char* GREEN  = "\033[32m";
inline const char* YELLOW = "\033[33m";
inline const char* RED    = "\033[31m";
inline const char* BOLD   = "\033[1m";

// Maps a float value to a visual intensity glyph
inline std::string activation_glyph(float val, float max_abs) {
    if (std::abs(val) < 1e-5f) return std::string(DIM) + "·" + RESET; // Dead / zero neuron
    float norm = std::min(1.0f, std::abs(val) / std::max(max_abs, 1e-5f));
    const char* color = (val >= 0.0f) ? GREEN : RED;

    if (norm < 0.25f) return std::string(color) + "░" + RESET;
    if (norm < 0.50f) return std::string(color) + "▒" + RESET;
    if (norm < 0.75f) return std::string(color) + "▓" + RESET;
    return std::string(color) + "█" + RESET;
}

// 1. RENDER NEURON NODES FOR THE CURRENT PREDICTION STEP
inline void draw_node_layers(
    const NNNCore& core,
    const Tensor& probs,
    const BPETokenizer& tok,
    const std::vector<uint32_t>& token_ids) {

    int last = core.cache_X0.rows - 1;
    std::cout << "\n" << BOLD << CYAN
              << "══════════════════════════════════════════════════════════\n"
              << "  NEURVANA LIVE NODE INSPECTOR (Focus Token: \""
              << tok.token_str(token_ids[last]) << "\")\n"
              << "══════════════════════════════════════════════════════════"
              << RESET << "\n";

    // Helper to print one layer's row of neurons
    auto print_layer = [&](const std::string& name, const Tensor& M, int row) {
        float max_abs = 0.01f;
        for (int c = 0; c < M.cols; ++c) {
            max_abs = std::max(max_abs, std::abs(M.at(row, c)));
        }

        int active = 0;
        std::cout << std::left << std::setw(24) << name << " [ ";
        for (int c = 0; c < M.cols; ++c) {
            float v = M.at(row, c);
            if (std::abs(v) > 1e-5f) active++;
            std::cout << activation_glyph(v, max_abs) << " ";
        }
        std::cout << "] (" << active << "/" << M.cols << " active)\n";
    };

    print_layer("1. Input Embed (X0)", core.cache_X0, last);
    print_layer("2. Post-Attn   (X1)", core.cache_X1, last);
    print_layer("3. BitNet ReLU (H) ", core.cache_H, last);

    // 4. Top-4 Output Neuron Probabilities
    std::cout << "\n" << BOLD << "4. Output Layer Top Candidates:" << RESET << "\n";
    std::vector<int> idx(probs.cols);
    for (int i = 0; i < probs.cols; ++i) idx[i] = i;

    std::partial_sort(idx.begin(), idx.begin() + std::min(4, probs.cols), idx.end(),
        [&](int a, int b) { return probs.at(last, a) > probs.at(last, b); });

    for (int k = 0; k < std::min(4, probs.cols); ++k) {
        int id = idx[k];
        float p = probs.at(last, id);
        int bar_len = static_cast<int>(p * 24.0f);

        std::cout << "   [" << std::setw(3) << id << ":\""
                  << std::left << std::setw(9) << tok.token_str(id) << "\"] "
                  << GREEN;
        for (int b = 0; b < bar_len; ++b) std::cout << "█";
        std::cout << DIM;
        for (int b = bar_len; b < 24; ++b) std::cout << "░";
        std::cout << RESET << " " << std::fixed << std::setprecision(1)
                  << (p * 100.0f) << "%\n";
    }
}

// 2. RENDER CAUSAL ATTENTION HEATMAP (Who looks at whom)
inline void draw_attention_map(
    const Tensor& A,
    const BPETokenizer& tok,
    const std::vector<uint32_t>& token_ids) {

    int T = A.rows;
    std::cout << "\n" << BOLD << YELLOW << "CAUSAL ATTENTION MATRIX (Rows attend to Cols):" << RESET << "\n";
    std::cout << "          ";
    for (int j = 0; j < T; ++j) {
        std::cout << std::left << std::setw(5) << tok.token_str(token_ids[j]).substr(0, 4);
    }
    std::cout << "\n";

    for (int i = 0; i < T; ++i) {
        std::cout << "  " << std::left << std::setw(8) << tok.token_str(token_ids[i]).substr(0, 7);
        for (int j = 0; j < T; ++j) {
            if (j > i) {
                std::cout << DIM << "  ×  " << RESET; // Masked future token
            } else {
                float w = A.at(i, j);
                if (w > 0.50f)      std::cout << GREEN << " ██  " << RESET;
                else if (w > 0.25f) std::cout << CYAN  << " ▓▓  " << RESET;
                else if (w > 0.10f) std::cout << " ▒▒  ";
                else                std::cout << DIM   << " ░░  " << RESET;
            }
        }
        std::cout << "\n";
    }
}

// 3. RENDER BITNET TERNARY WEIGHT CIRCUIT ({-1, 0, +1})
inline void draw_bitnet_circuit(const std::string& label, const BitTensor& B) {
    int zeros = 0, total = B.rows * B.cols;
    for (int r = 0; r < B.rows; ++r) {
        for (int c = 0; c < B.cols; ++c) {
            if (B.get_trit(r, c) == 0) zeros++;
        }
    }
    float sparsity = 100.0f * static_cast<float>(zeros) / static_cast<float>(total);

    std::cout << "\n" << BOLD << "BITNET TERNARY CIRCUIT: " << label << RESET
              << " (" << B.rows << "x" << B.cols
              << " | Sparsity: " << std::fixed << std::setprecision(1) << sparsity << "% skipped)\n";

    int max_r = std::min(B.rows, 8); // Cap preview at 8 rows so terminal stays clean
    for (int r = 0; r < max_r; ++r) {
        std::cout << "  │ ";
        for (int c = 0; c < B.cols; ++c) {
            int8_t t = B.get_trit(r, c);
            if (t == 1)       std::cout << GREEN << "+" << RESET;
            else if (t == -1) std::cout << RED   << "-" << RESET;
            else              std::cout << DIM   << "·" << RESET;
        }
        std::cout << " │\n";
    }
    if (B.rows > max_r) {
        std::cout << DIM << "  ... (" << (B.rows - max_r) << " more rows)\n" << RESET;
    }
}

} // namespace viz
