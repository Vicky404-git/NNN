#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "checkpoint.hpp"
#include "core.hpp"
#include "nv_viz.hpp"
#include "tensor.hpp"
#include "tokenizer.hpp"
#include "viz.hpp"

namespace {

std::string unescape_cli_prompt(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '\\' && i + 1 < raw.size()) {
            char next = raw[i + 1];
            if (next == 'n')  { out.push_back('\n'); ++i; continue; }
            if (next == 't')  { out.push_back('\t'); ++i; continue; }
            if (next == 'r')  { out.push_back('\r'); ++i; continue; }
            if (next == '\\') { out.push_back('\\'); ++i; continue; }
        }
        out.push_back(raw[i]);
    }
    return out;
}

std::vector<uint32_t> parse_token_ids(const std::string& csv) {
    std::vector<uint32_t> ids;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            ids.push_back(static_cast<uint32_t>(std::stoul(item)));
        }
    }
    return ids;
}

} // namespace

int main(int argc, char** argv) {
    std::string ckpt_path = "build/poem.nnn";
    std::string prompt =
        "Thy soul know'st not the depth of my yearning \n\n "
        "hold those silky hands of thine \n\n s";
    std::string token_ids_csv;
    std::string dump_logits_path;
    float temperature  = 0.0f;
    int max_new_tokens = 14;
    int top_k          = 4;
    int ctx_len        = 64;
    bool open_browser  = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--load" && i + 1 < argc) {
            ckpt_path = argv[++i];
        } else if (arg == "--prompt" && i + 1 < argc) {
            prompt = unescape_cli_prompt(argv[++i]);
        } else if (arg == "--token-ids" && i + 1 < argc) {
            token_ids_csv = argv[++i];
        } else if (arg == "--dump-logits" && i + 1 < argc) {
            dump_logits_path = argv[++i];
            open_browser = false;
        } else if (arg == "--temp" && i + 1 < argc) {
            temperature = std::stof(argv[++i]);
        } else if (arg == "--steps" && i + 1 < argc) {
            max_new_tokens = std::stoi(argv[++i]);
        } else if (arg == "--top-k" && i + 1 < argc) {
            top_k = std::stoi(argv[++i]);
        } else if (arg == "--ctx" && i + 1 < argc) {
            ctx_len = std::stoi(argv[++i]);
        } else if (arg == "--no-browser") {
            open_browser = false;
        } else if (!arg.empty() && arg[0] != '-') {
            ckpt_path = arg;
        }
    }

    // 1. Load .nnn checkpoint
    NNNCheckpoint model = ckpt::load(ckpt_path);
    std::vector<uint32_t> tokens = token_ids_csv.empty()
        ? model.tok.encode(prompt)
        : parse_token_ids(token_ids_csv);

    if (tokens.empty()) {
        throw std::runtime_error("Input token sequence is empty.");
    }
    for (uint32_t tid : tokens) {
        if (tid >= model.tok.vocab.size()) {
            throw std::runtime_error("Token ID out of vocabulary range: " + std::to_string(tid));
        }
    }

    // Parity / single-pass logits dump mode for cross-language tests
    if (!dump_logits_path.empty()) {
        int T = static_cast<int>(tokens.size());
        Tensor X0(T, model.core.d_model);
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < model.core.d_model; ++d) {
                X0.at(t, d) = model.W_tok.at(tokens[t], d);
            }
        }
        Tensor X2 = model.core.forward(X0);
        Tensor logits = add_bias(matmul(X2, model.W_head), model.b_head);

        std::ofstream out(dump_logits_path, std::ios::binary);
        if (!out.is_open()) {
            throw std::runtime_error("Failed to open logits output file: " + dump_logits_path);
        }
        out.write(reinterpret_cast<const char*>(logits.data.data()),
                  logits.data.size() * sizeof(float));
        return out.good() ? 0 : 1;
    }

    std::mt19937 rng(42);
    nv_viz::TraceReport report("viz/traces");

    std::cout << "[ckpt] Loaded " << ckpt_path
              << " (vocab=" << model.tok.vocab.size()
              << ", d_model=" << model.core.d_model
              << ", hidden=" << model.core.hidden_dim << ")\n"
              << "Prompt tokens: " << tokens.size()
              << " | T=" << temperature
              << " | top_k=" << top_k
              << " | steps=" << max_new_tokens << "\n"
              << "------------------------------------------------------------------\n";

    // 3. Autoregressive generation loop
    for (int step = 0; step < max_new_tokens; ++step) {
        int start = std::max(0, static_cast<int>(tokens.size()) - ctx_len);
        std::vector<uint32_t> window_ids(tokens.begin() + start, tokens.end());
        int T = static_cast<int>(window_ids.size());

        Tensor X0(T, model.core.d_model);
        std::vector<std::string> window_tokens;
        window_tokens.reserve(T);

        for (int t = 0; t < T; ++t) {
            uint32_t tid = window_ids[t];
            window_tokens.push_back(model.tok.token_str(tid));
            for (int d = 0; d < model.core.d_model; ++d) {
                X0.at(t, d) = model.W_tok.at(tid, d);
            }
        }

        Tensor X2 = model.core.forward(X0, window_tokens, step, &report);

        Tensor logits = add_bias(matmul(X2, model.W_head), model.b_head);
        Tensor probs  = softmax(logits);
        int last      = T - 1;

        uint32_t next_id = static_cast<uint32_t>(
            sample_top_k(logits, last, temperature, top_k, rng)
        );
        float top_prob = probs.at(last, next_id);

        int active_h = 0;
        for (int h = 0; h < model.core.hidden_dim; ++h) {
            if (model.core.cache_H.at(last, h) > 1e-5f) active_h++;
        }

        std::cout << "step " << std::setw(2) << step
                  << " | id=" << std::setw(3) << next_id
                  << " | tok=\"" << std::left << std::setw(10) << model.tok.token_str(next_id) << "\""
                  << std::right << " (" << std::fixed << std::setprecision(1) << std::setw(5) << (top_prob * 100.0f) << "%)"
                  << " | H active=" << std::setw(2) << active_h << "/" << model.core.hidden_dim << "\n";

        tokens.push_back(next_id);

        if (step == max_new_tokens - 1) {
            viz::draw_node_layers(model.core, probs, model.tok, window_ids);
            viz::export_web_graph(model.core, probs, model.tok, window_ids, "viz/graph_data.js", &model.W_head, &report);
        }
    }

    std::cout << "------------------------------------------------------------------\n"
              << "Full Generated Text:\n> " << model.tok.decode(tokens) << "\n";

    report.show(open_browser);
    return 0;
}
