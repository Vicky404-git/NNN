#pragma once
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "bitnet.hpp"
#include "core.hpp"
#include "nv_viz.hpp"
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
    if (std::abs(val) < 1e-5f) return std::string(DIM) + "·" + RESET;
    float norm = std::min(1.0f, std::abs(val) / std::max(max_abs, 1e-5f));
    const char* color = (val >= 0.0f) ? GREEN : RED;

    if (norm < 0.25f) return std::string(color) + "░" + RESET;
    if (norm < 0.50f) return std::string(color) + "▒" + RESET;
    if (norm < 0.75f) return std::string(color) + "▓" + RESET;
    return std::string(color) + "█" + RESET;
}

// 1. RENDER NEURON NODES FOR THE CURRENT PREDICTION STEP (Terminal)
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

// 2. RENDER CAUSAL ATTENTION HEATMAP (Terminal)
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
                std::cout << DIM << "  ×  " << RESET;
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

// 3. RENDER BITNET TERNARY WEIGHT CIRCUIT (Terminal)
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

    int max_r = std::min(B.rows, 8);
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

// Escape arbitrary UTF-8 / token strings safely for JSON output
inline std::string json_escape(const std::string& s) {
    std::ostringstream oss;
    for (unsigned char c : s) {
        switch (c) {
            case '"':  oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\b': oss << "\\b";  break;
            case '\f': oss << "\\f";  break;
            case '\n': oss << "\\n";  break;
            case '\r': oss << "\\r";  break;
            case '\t': oss << "\\t";  break;
            default:
                if (c < 0x20) {
                    oss << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c);
                } else {
                    oss << static_cast<char>(c);
                }
        }
    }
    return oss.str();
}

// 4. EXPORT FULL NODE, BRANCH & TRACE TOPOLOGY FOR GUI VISUALIZER (viz/index.html)
inline void export_web_graph(
    const NNNCore& core,
    const Tensor& probs,
    const BPETokenizer& tok,
    const std::vector<uint32_t>& token_ids,
    const std::string& filepath = "viz/graph_data.js",
    const Tensor* W_head = nullptr,
    const nv_viz::TraceReport* report = nullptr) {

    if (core.cache_X0.rows == 0 || token_ids.empty()) return;

    std::filesystem::path out_path(filepath);
    std::filesystem::path viz_dir = out_path.has_parent_path() ? out_path.parent_path() : std::filesystem::path(".");
    if (out_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(viz_dir, ec);
    }

    std::ofstream out(filepath);
    if (!out.is_open()) {
        std::cerr << RED << "[viz] Failed to open " << filepath << RESET << "\n";
        return;
    }

    int T = core.cache_X0.rows;
    int last = T - 1;
    int D = core.d_model;
    int H = core.hidden_dim;

    // Recompute final post-FFN residual vector X2 = X1 + bit_matmul(H, W2_bit) for display
    Tensor F = bit_matmul(core.cache_H, core.cache_W2_bit);
    std::vector<float> X2_last(D, 0.0f);
    for (int d = 0; d < D; ++d) {
        X2_last[d] = core.cache_X1.at(last, d) + F.at(last, d);
    }

    // Top-8 predicted tokens
    int top_k = std::min(8, probs.cols);
    std::vector<int> top_idx(probs.cols);
    for (int i = 0; i < probs.cols; ++i) top_idx[i] = i;
    std::partial_sort(top_idx.begin(), top_idx.begin() + top_k, top_idx.end(),
        [&](int a, int b) { return probs.at(last, a) > probs.at(last, b); });

    out << std::fixed << std::setprecision(5);
    out << "// Auto-generated by Neurvana (include/viz.hpp)\n";
    out << "window.NNN_GRAPH = {\n";
    out << "  \"meta\": {\n";
    out << "    \"d_model\": " << D << ",\n";
    out << "    \"hidden_dim\": " << H << ",\n";
    out << "    \"seq_len\": " << T << ",\n";
    out << "    \"w1_scale\": " << core.cache_W1_bit.scale << ",\n";
    out << "    \"w2_scale\": " << core.cache_W2_bit.scale << "\n";
    out << "  },\n";

    // Sequence tokens
    out << "  \"tokens\": [\n";
    for (int t = 0; t < T; ++t) {
        uint32_t tid = token_ids[t];
        out << "    {\"id\": " << tid << ", \"text\": \"" << json_escape(tok.token_str(tid)) << "\"}"
            << (t + 1 < T ? "," : "") << "\n";
    }
    out << "  ],\n";

    // Causal attention matrix (T x T)
    out << "  \"attention\": [\n";
    for (int i = 0; i < T; ++i) {
        out << "    [";
        for (int j = 0; j < T; ++j) {
            if (j > i) out << "null";
            else out << core.cache_A.at(i, j);
            if (j + 1 < T) out << ", ";
        }
        out << "]" << (i + 1 < T ? "," : "") << "\n";
    }
    out << "  ],\n";

    // Layer node activations for focus token
    auto write_vec = [&](const std::string& key, const std::vector<float>& vals) {
        out << "    \"" << key << "\": [";
        for (size_t i = 0; i < vals.size(); ++i) {
            out << vals[i] << (i + 1 < vals.size() ? ", " : "");
        }
        out << "]";
    };

    std::vector<float> x0_v(D), x1_v(D), h_v(H);
    for (int d = 0; d < D; ++d) {
        x0_v[d] = core.cache_X0.at(last, d);
        x1_v[d] = core.cache_X1.at(last, d);
    }
    for (int h = 0; h < H; ++h) {
        h_v[h] = core.cache_H.at(last, h);
    }

    out << "  \"nodes\": {\n";
    write_vec("X0", x0_v); out << ",\n";
    write_vec("X1", x1_v); out << ",\n";
    write_vec("H",  h_v);  out << ",\n";
    write_vec("X2", X2_last); out << "\n";
    out << "  },\n";

    // Top-K output predictions
    out << "  \"outputs\": [\n";
    for (int k = 0; k < top_k; ++k) {
        int id = top_idx[k];
        out << "    {\"id\": " << id
            << ", \"text\": \"" << json_escape(tok.token_str(id)) << "\""
            << ", \"prob\": " << probs.at(last, id) << "}"
            << (k + 1 < top_k ? "," : "") << "\n";
    }
    out << "  ],\n";

    // Attention Value projection weights Wv (D x D)
    out << "  \"Wv\": [\n";
    for (int r = 0; r < D; ++r) {
        out << "    [";
        for (int c = 0; c < D; ++c) {
            out << core.Wv.at(r, c) << (c + 1 < D ? ", " : "");
        }
        out << "]" << (r + 1 < D ? "," : "") << "\n";
    }
    out << "  ],\n";

    // BitNet W1 ternary trits {-1, 0, +1} (D x H)
    out << "  \"W1_trits\": [\n";
    for (int r = 0; r < D; ++r) {
        out << "    [";
        for (int c = 0; c < H; ++c) {
            out << static_cast<int>(core.cache_W1_bit.get_trit(r, c)) << (c + 1 < H ? ", " : "");
        }
        out << "]" << (r + 1 < D ? "," : "") << "\n";
    }
    out << "  ],\n";

    // BitNet W2 ternary trits {-1, 0, +1} (H x D)
    out << "  \"W2_trits\": [\n";
    for (int r = 0; r < H; ++r) {
        out << "    [";
        for (int c = 0; c < D; ++c) {
            out << static_cast<int>(core.cache_W2_bit.get_trit(r, c)) << (c + 1 < D ? ", " : "");
        }
        out << "]" << (r + 1 < H ? "," : "") << "\n";
    }
    out << "  ],\n";

    // Readout head weights (D x top_k)
    out << "  \"W_head_top\": [\n";
    for (int d = 0; d < D; ++d) {
        out << "    [";
        for (int k = 0; k < top_k; ++k) {
            float w = (W_head != nullptr) ? W_head->at(d, top_idx[k]) : 0.0f;
            out << w << (k + 1 < top_k ? ", " : "");
        }
        out << "]" << (d + 1 < D ? "," : "") << "\n";
    }
    out << "  ],\n";

    // Connected Trace SVG entries from nv_viz::TraceReport
    out << "  \"traces\": [\n";
    if (report != nullptr) {
        const auto& entries = report->entries();
        std::error_code ec;
        std::filesystem::path rel_dir = std::filesystem::relative(report->out_dir(), viz_dir, ec);
        std::string prefix = (!ec && !rel_dir.empty() && rel_dir != ".") ? (rel_dir.generic_string() + "/") : "";

        for (size_t i = 0; i < entries.size(); ++i) {
            out << "    {\"title\": \"" << json_escape(entries[i].title) << "\""
                << ", \"file\": \"" << json_escape(prefix + entries[i].filename) << "\"}"
                << (i + 1 < entries.size() ? "," : "") << "\n";
        }
    }
    out << "  ]\n";
    out << "};\n";

    std::cout << CYAN << "[viz] Exported interactive node graph & traces -> " << filepath << RESET << "\n";
}

} // namespace viz
