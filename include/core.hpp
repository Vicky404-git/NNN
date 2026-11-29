#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
#include "tensor.hpp"
#include "bitnet.hpp"

// Universal NNN Core Backbone: processes ANY (seq_len x d_model) tensor using RoPE + BitNet
struct NNNCore {
    int d_model;
    int hidden_dim;

    // 1. Causal Self-Attention weights
    Tensor Wq, Wk, Wv;

    // 2. BitNet Feed-Forward Network shadow weights (Quantized to {-1, 0, +1} in forward pass)
    Tensor W1_fp32, W2_fp32;

    // Cached activations from forward pass (needed for backward pass)
    Tensor cache_X0, cache_Q, cache_K, cache_V, cache_A;
    Tensor cache_X1, cache_H_pre, cache_H;
    BitTensor cache_W1_bit, cache_W2_bit;

    NNNCore(int d_model_, int hidden_dim_, unsigned int seed = 42)
        : d_model(d_model_),
          hidden_dim(hidden_dim_),
          Wq(d_model_, d_model_),
          Wk(d_model_, d_model_),
          Wv(d_model_, d_model_),
          W1_fp32(d_model_, hidden_dim_),
          W2_fp32(hidden_dim_, d_model_) {
        assert(d_model_ % 2 == 0 && "d_model must be even for Rotary Position Embeddings (RoPE)!");
        Wq.fill_random(0.15f, seed + 1);
        Wk.fill_random(0.15f, seed + 2);
        Wv.fill_random(0.15f, seed + 3);
        W1_fp32.fill_random(0.25f, seed + 4);
        W2_fp32.fill_random(0.25f, seed + 5);
    }

    // ROTARY POSITION EMBEDDINGS (RoPE): Rotates 2D feature pairs by position angle (t * freq)
    // When inverse=true, applies R^T (transpose rotation) for analytical backpropagation
    static Tensor apply_rope(const Tensor& X, bool inverse = false) {
        assert(X.cols % 2 == 0 && "RoPE requires an even feature dimension!");
        Tensor out(X.rows, X.cols);
        int half = X.cols / 2;

        for (int t = 0; t < X.rows; ++t) {
            for (int p = 0; p < half; ++p) {
                float freq = std::pow(10000.0f, -2.0f * static_cast<float>(p) / static_cast<float>(X.cols));
                float angle = static_cast<float>(t) * freq;
                float c = std::cos(angle);
                float s = std::sin(angle);

                float x0 = X.at(t, 2 * p);
                float x1 = X.at(t, 2 * p + 1);

                if (!inverse) {
                    out.at(t, 2 * p)     = x0 * c - x1 * s;
                    out.at(t, 2 * p + 1) = x0 * s + x1 * c;
                } else {
                    out.at(t, 2 * p)     =  x0 * c + x1 * s;
                    out.at(t, 2 * p + 1) = -x0 * s + x1 * c;
                }
            }
        }
        return out;
    }

    // FORWARD PASS: Input (T x d_model) -> Contextualized Output (T x d_model)
    Tensor forward(const Tensor& X0) {
        int T = X0.rows;
        cache_X0 = X0;

        // --- Stage A: Causal Self-Attention with RoPE ---
        Tensor Q_raw = matmul(X0, Wq);
        Tensor K_raw = matmul(X0, Wk);
        cache_Q = apply_rope(Q_raw, false);
        cache_K = apply_rope(K_raw, false);
        cache_V = matmul(X0, Wv);

        float scale = 1.0f / std::sqrt(static_cast<float>(d_model));
        Tensor S(T, T, -1e9f); // -1e9 masks out future tokens (j > i)

        for (int i = 0; i < T; ++i) {
            for (int j = 0; j <= i; ++j) {
                float dot = 0.0f;
                for (int d = 0; d < d_model; ++d) {
                    dot += cache_Q.at(i, d) * cache_K.at(j, d);
                }
                S.at(i, j) = dot * scale;
            }
        }

        cache_A = softmax(S);                 // Attention probabilities (T x T)
        Tensor C = matmul(cache_A, cache_V);  // Weighted context vectors (T x D)

        // Residual connection 1
        cache_X1 = add_tensors(X0, C);

        // --- Stage B: Multiplication-Free BitNet FFN ({-1, 0, +1} weights) ---
        cache_W1_bit = BitTensor::from_float(W1_fp32);
        cache_W2_bit = BitTensor::from_float(W2_fp32);

        cache_H_pre = bit_matmul(cache_X1, cache_W1_bit);
        cache_H = relu(cache_H_pre);
        Tensor F = bit_matmul(cache_H, cache_W2_bit);

        // Residual connection 2
        return add_tensors(cache_X1, F);
    }

    // BACKWARD PASS: Propagates gradients dX2 backward & updates weights (RoPE + BitNet STE)
    Tensor backward(const Tensor& dX2, float lr) {
        int T = cache_X0.rows;
        float scale = 1.0f / std::sqrt(static_cast<float>(d_model));

        // --- Stage B Backward: BitNet FFN + Straight-Through Estimator (STE) ---
        Tensor dF = dX2;
        Tensor dX1 = dX2;

        Tensor W2_eff = dequantize(cache_W2_bit);
        Tensor dH = matmul(dF, transpose(W2_eff));
        Tensor dW2 = matmul(transpose(cache_H), dF);

        Tensor dH_pre(T, hidden_dim, 0.0f);
        for (size_t i = 0; i < dH.data.size(); ++i) {
            dH_pre.data[i] = (cache_H_pre.data[i] > 0.0f) ? dH.data[i] : 0.0f;
        }

        Tensor W1_eff = dequantize(cache_W1_bit);
        dX1 = add_tensors(dX1, matmul(dH_pre, transpose(W1_eff)));
        Tensor dW1 = matmul(transpose(cache_X1), dH_pre);

        sgd_step(W1_fp32, dW1, lr, true);
        sgd_step(W2_fp32, dW2, lr, true);

        // --- Stage A Backward: Causal Self-Attention + Inverse RoPE ---
        Tensor dC = dX1;
        Tensor dX0 = dX1;

        Tensor dA = matmul(dC, transpose(cache_V));
        Tensor dV = matmul(transpose(cache_A), dC);

        Tensor dS(T, T, 0.0f);
        for (int i = 0; i < T; ++i) {
            float row_dot = 0.0f;
            for (int j = 0; j <= i; ++j) {
                row_dot += dA.at(i, j) * cache_A.at(i, j);
            }
            for (int j = 0; j <= i; ++j) {
                dS.at(i, j) = cache_A.at(i, j) * (dA.at(i, j) - row_dot) * scale;
            }
        }

        Tensor dQ_rot = matmul(dS, cache_K);
        Tensor dK_rot = matmul(transpose(dS), cache_Q);

        // Un-rotate gradients back through RoPE before hitting Wq and Wk
        Tensor dQ = apply_rope(dQ_rot, true);
        Tensor dK = apply_rope(dK_rot, true);

        Tensor dWq = matmul(transpose(cache_X0), dQ);
        Tensor dWk = matmul(transpose(cache_X0), dK);
        Tensor dWv = matmul(transpose(cache_X0), dV);

        dX0 = add_tensors(dX0, matmul(dQ, transpose(Wq)));
        dX0 = add_tensors(dX0, matmul(dK, transpose(Wk)));
        dX0 = add_tensors(dX0, matmul(dV, transpose(Wv)));

        sgd_step(Wq, dWq, lr, false);
        sgd_step(Wk, dWk, lr, false);
        sgd_step(Wv, dWv, lr, false);

        return dX0;
    }

private:
    static Tensor add_tensors(const Tensor& A, const Tensor& B) {
        Tensor out(A.rows, A.cols);
        for (size_t i = 0; i < A.data.size(); ++i) out.data[i] = A.data[i] + B.data[i];
        return out;
    }

    static Tensor dequantize(const BitTensor& B) {
        Tensor W(B.rows, B.cols);
        for (int r = 0; r < B.rows; ++r) {
            for (int c = 0; c < B.cols; ++c) {
                W.at(r, c) = static_cast<float>(B.get_trit(r, c)) * B.scale;
            }
        }
        return W;
    }

    static void sgd_step(Tensor& W, const Tensor& dW, float lr, bool clamp_weights) {
        for (size_t i = 0; i < W.data.size(); ++i) {
            W.data[i] -= lr * dW.data[i];
            if (clamp_weights) {
                W.data[i] = std::max(-1.0f, std::min(1.0f, W.data[i]));
            }
        }
    }
};
