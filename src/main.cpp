#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include "bitnet.hpp"
#include "checkpoint.hpp"
#include "core.hpp"
#include "tensor.hpp"
#include "tokenizer.hpp"
#include "viz.hpp"

int main(int argc, char** argv) {
    std::string load_path;
    std::string save_path;
    std::string prompt = "the network";
    int steps = 8;
    float temperature = 0.75f;
    int top_k = 4;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--load" && i + 1 < argc) load_path = argv[++i];
        else if (arg == "--save" && i + 1 < argc) save_path = argv[++i];
        else if (arg == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (arg == "--steps" && i + 1 < argc) steps = std::stoi(argv[++i]);
        else if (arg == "--temp" && i + 1 < argc) temperature = std::stof(argv[++i]);
        else if (arg == "--top-k" && i + 1 < argc) top_k = std::stoi(argv[++i]);
    }

    NNNCheckpoint model(16, 32);

    if (!load_path.empty()) {
        model = ckpt::load(load_path);
        std::cout << "[ckpt] Loaded " << load_path
                  << " (vocab=" << model.tok.vocab.size()
                  << ", d_model=" << model.core.d_model
                  << ", hidden=" << model.core.hidden_dim << ")\n";
    } else {
        std::string corpus =
            "the neural network learns the patterns in the data. "
            "the network predicts the next token in the sequence.";
        model.tok.train(corpus, 25);

        std::vector<uint32_t> full_ids = model.tok.encode(corpus);
        int vocab_size = static_cast<int>(model.tok.vocab.size());
        int d_model = model.core.d_model;

        model.W_tok = Tensor(vocab_size, d_model);
        model.W_head = Tensor(d_model, vocab_size);
        model.b_head = Tensor(1, vocab_size, 0.0f);
        model.W_tok.fill_random(0.2f, 10);
        model.W_head.fill_random(0.2f, 30);

        int T = static_cast<int>(full_ids.size()) - 1;
        std::vector<uint32_t> inputs(full_ids.begin(), full_ids.end() - 1);
        std::vector<uint32_t> targets(full_ids.begin() + 1, full_ids.end());

        std::cout << "Training Neurvana Core with RoPE (" << T << " tokens, d_model=" << d_model << ")...\n";
        float lr = 0.15f;
        for (int epoch = 1; epoch <= 300; ++epoch) {
            Tensor X0(T, d_model);
            for (int t = 0; t < T; ++t)
                for (int d = 0; d < d_model; ++d)
                    X0.at(t, d) = model.W_tok.at(inputs[t], d);

            Tensor H_core = model.core.forward(X0);
            Tensor logits = add_bias(matmul(H_core, model.W_head), model.b_head);
            Tensor probs = softmax(logits);

            float loss = 0.0f;
            Tensor dLogits(T, vocab_size, 0.0f);
            for (int t = 0; t < T; ++t) {
                uint32_t target = targets[t];
                loss -= std::log(std::max(probs.at(t, target), 1e-9f));
                for (int v = 0; v < vocab_size; ++v) {
                    float grad = probs.at(t, v) - (v == static_cast<int>(target) ? 1.0f : 0.0f);
                    dLogits.at(t, v) = grad / static_cast<float>(T);
                }
            }
            loss /= static_cast<float>(T);

            if (epoch == 1 || epoch % 50 == 0) {
                std::cout << "  Epoch " << epoch << " | Cross-Entropy Loss: " << loss << "\n";
            }

            Tensor dH_core = matmul(dLogits, transpose(model.W_head));
            Tensor dW_head = matmul(transpose(H_core), dLogits);
            for (size_t i = 0; i < model.W_head.data.size(); ++i)
                model.W_head.data[i] -= lr * dW_head.data[i];
            for (int t = 0; t < T; ++t)
                for (int v = 0; v < vocab_size; ++v)
                    model.b_head.at(0, v) -= lr * dLogits.at(t, v);

            Tensor dX0 = model.core.backward(dH_core, lr);
            for (int t = 0; t < T; ++t)
                for (int d = 0; d < d_model; ++d)
                    model.W_tok.at(inputs[t], d) -= lr * dX0.at(t, d);
        }

        if (!save_path.empty()) {
            if (ckpt::save(save_path, model.tok, model.W_tok, model.W_head, model.b_head, model.core)) {
                std::cout << "[ckpt] Saved binary checkpoint -> " << save_path << "\n";
            }
        }
    }

    // Autoregressive Generation
    std::vector<uint32_t> gen_ids = model.tok.encode(prompt);
    Tensor last_probs;
    std::vector<uint32_t> last_gen_ids;
    std::mt19937 rng(42);
    int d_model = model.core.d_model;

    std::cout << "\nPrompt: \"" << prompt << "\" (T=" << temperature << ", top_k=" << top_k << ")\nGenerating next tokens: ";
    for (int step = 0; step < steps; ++step) {
        int cur_len = static_cast<int>(gen_ids.size());
        Tensor X0(cur_len, d_model);
        for (int t = 0; t < cur_len; ++t)
            for (int d = 0; d < d_model; ++d)
                X0.at(t, d) = model.W_tok.at(gen_ids[t], d);

        Tensor H_core = model.core.forward(X0);
        Tensor logits = add_bias(matmul(H_core, model.W_head), model.b_head);
        Tensor probs = softmax(logits);

        int last = cur_len - 1;
        int next_id = sample_top_k(logits, last, temperature, top_k, rng);

        viz::draw_node_layers(model.core, probs, model.tok, gen_ids);
        viz::draw_attention_map(model.core.cache_A, model.tok, gen_ids);

        last_probs = probs;
        last_gen_ids = gen_ids;

        gen_ids.push_back(static_cast<uint32_t>(next_id));
        std::cout << "[" << model.tok.token_str(next_id) << " "
                  << static_cast<int>(probs.at(last, next_id) * 100.0f) << "%] ";
    }

    viz::draw_bitnet_circuit("W1_bit", model.core.cache_W1_bit);
    viz::export_web_graph(model.core, last_probs, model.tok, last_gen_ids, "viz/graph_data.js", &model.W_head);
    std::cout << "\n\nFull Generated Text:\n> " << model.tok.decode(gen_ids) << "\n";
    return 0;
}
