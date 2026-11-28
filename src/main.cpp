#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include "tokenizer.hpp"
#include "tensor.hpp"
#include "bitnet.hpp"
#include "core.hpp"
#include "viz.hpp"

int main() {
    // 1. Train BPE Tokenizer
    BPETokenizer tok;
    std::string corpus =
        "the neural network learns the patterns in the data. "
        "the network predicts the next token in the sequence.";
    tok.train(corpus, 25);

    std::vector<uint32_t> full_ids = tok.encode(corpus);
    int vocab_size = static_cast<int>(tok.vocab.size());
    int max_seq = static_cast<int>(full_ids.size());
    int d_model = 16;
    int hidden_dim = 32;

    // 2. Text Modality Encoder (Token + Position Embeddings) & Text Output Head
    Tensor W_tok(vocab_size, d_model);
    Tensor W_pos(max_seq, d_model);
    Tensor W_head(d_model, vocab_size);
    Tensor b_head(1, vocab_size, 0.0f);

    W_tok.fill_random(0.2f, 10);
    W_pos.fill_random(0.1f, 20);
    W_head.fill_random(0.2f, 30);

    // 3. Universal NNN Core Backbone (Causal Attention + 2-bit BitNet FFN)
    NNNCore core(d_model, hidden_dim, 42);

    // Input = tokens[0 .. N-2], Target = tokens[1 .. N-1] (shifted by 1!)
    int T = max_seq - 1;
    std::vector<uint32_t> inputs(full_ids.begin(), full_ids.end() - 1);
    std::vector<uint32_t> targets(full_ids.begin() + 1, full_ids.end());

    std::cout << "Training NNN Core (" << T << " tokens, d_model=" << d_model << ")...\n";

    // 4. Training Loop (Forward -> Cross-Entropy Loss -> Backward -> SGD)
    float lr = 0.15f;
    for (int epoch = 1; epoch <= 300; ++epoch) {
        // Encode tokens + positions -> (T x d_model)
        Tensor X0(T, d_model);
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < d_model; ++d) {
                X0.at(t, d) = W_tok.at(inputs[t], d) + W_pos.at(t, d);
            }
        }

        // Core Forward + Text Head
        Tensor H_core = core.forward(X0);
        Tensor logits = add_bias(matmul(H_core, W_head), b_head);
        Tensor probs = softmax(logits);

        // Compute Cross-Entropy Loss & Gradient dLogits
        float loss = 0.0f;
        Tensor dLogits(T, vocab_size, 0.0f);
        for (int t = 0; t < T; ++t) {
            uint32_t target = targets[t];
            float p_true = probs.at(t, target);
            loss -= std::log(std::max(p_true, 1e-9f));

            for (int v = 0; v < vocab_size; ++v) {
                float grad = probs.at(t, v) - (v == static_cast<int>(target) ? 1.0f : 0.0f);
                dLogits.at(t, v) = grad / static_cast<float>(T);
            }
        }
        loss /= static_cast<float>(T);

        if (epoch == 1 || epoch % 50 == 0) {
            std::cout << "  Epoch " << epoch << " | Cross-Entropy Loss: " << loss << "\n";
        }

        // Backprop through Text Head
        Tensor dH_core = matmul(dLogits, transpose(W_head));
        Tensor dW_head = matmul(transpose(H_core), dLogits);
        for (size_t i = 0; i < W_head.data.size(); ++i) W_head.data[i] -= lr * dW_head.data[i];
        for (int t = 0; t < T; ++t) {
            for (int v = 0; v < vocab_size; ++v) b_head.at(0, v) -= lr * dLogits.at(t, v);
        }

        // Backprop through NNN Core (Attention + BitNet STE)
        Tensor dX0 = core.backward(dH_core, lr);

        // Update Token & Position Embeddings
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < d_model; ++d) {
                W_tok.at(inputs[t], d) -= lr * dX0.at(t, d);
                W_pos.at(t, d) -= lr * dX0.at(t, d);
            }
        }
    }

    // 5. Autoregressive Next-Word Generation!
    std::string prompt = "the network";
    std::vector<uint32_t> gen_ids = tok.encode(prompt);

    std::cout << "\nPrompt: \"" << prompt << "\"\nGenerating next tokens: ";
    for (int step = 0; step < 8; ++step) {
        int cur_len = std::min(static_cast<int>(gen_ids.size()), max_seq);
        Tensor X0(cur_len, d_model);
        for (int t = 0; t < cur_len; ++t) {
            for (int d = 0; d < d_model; ++d) {
                X0.at(t, d) = W_tok.at(gen_ids[t], d) + W_pos.at(t, d);
            }
        }

        Tensor H_core = core.forward(X0);
        Tensor logits = add_bias(matmul(H_core, W_head), b_head);
        Tensor probs = softmax(logits);

        // Pick highest-probability next token from the last position
        int last = cur_len - 1;
        int next_id = 0;
        for (int v = 1; v < vocab_size; ++v) {
            if (probs.at(last, v) > probs.at(last, next_id)) next_id = v;
        }

        viz::draw_node_layers(core, probs, tok, gen_ids);
        viz::draw_attention_map(core.cache_A, tok, gen_ids);
        viz::draw_bitnet_circuit("W1_bit (16 -> 32)", core.cache_W1_bit);

        gen_ids.push_back(static_cast<uint32_t>(next_id));
        std::cout << "[" << tok.token_str(next_id) << " "
                  << static_cast<int>(probs.at(last, next_id) * 100.0f) << "%] ";
    }

    std::cout << "\n\nFull Generated Text:\n> " << tok.decode(gen_ids) << "\n";

    return 0;
}
