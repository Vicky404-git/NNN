#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
#include "tensor.hpp"
#include "bitnet.hpp"

// Universal NNN Core Backbone: Pre-RMSNorm + RoPE Causal Attention + 2-bit BitNet FFN
struct NNNCore {
    int d_model;
    int hidden_dim;

    // 1. Pre-RMSNorm learnable scales
    Tensor rms1_gamma, rms2_gamma;

    // 2. Causal Self-Attention weights
    Tensor Wq, Wk, Wv;

    // 3. BitNet Feed-Forward Network shadow weights (Quantized to {-1, 0, +1} in forward pass)
    Tensor W1_fp32, W2_fp32;

    // Cached activations from forward pass (needed for backward pass & viz)
    Tensor cache_X0, cache_X0_norm, cache_Q, cache_K, cache_V, cache_A;
    Tensor cache_X1, cache_X1_norm, cache_H_pre, cache_H;
    BitTensor cache_W1_bit, cache_W2_bit;
    // Pre-quantized 2-bit weights loaded directly from .nnn checkpoints
    bool use_prequantized_ffn = false;
    BitTensor prequant_W1_bit, prequant_W2_bit;

    NNNCore(int d_model_, int hidden_dim_, unsigned int seed = 42)
        : d_model(d_model_),
          hidden_dim(hidden_dim_),
          rms1_gamma(1, d_model_, 1.0f),
          rms2_gamma(1, d_model_, 1.0f),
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

    // ROTARY POSITION EMBEDDINGS (RoPE)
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

        // --- Stage A: Pre-RMSNorm + Causal Self-Attention with RoPE ---
        cache_X0_norm = rmsnorm(X0, rms1_gamma);
        Tensor Q_raw = matmul(cache_X0_norm, Wq);
        Tensor K_raw = matmul(cache_X0_norm, Wk);
        cache_Q = apply_rope(Q_raw, false);
        cache_K = apply_rope(K_raw, false);
        cache_V = matmul(cache_X0_norm, Wv);

        float scale = 1.0f / std::sqrt(static_cast<float>(d_model));
        Tensor S(T, T, -1e9f);

        for (int i = 0; i < T; ++i) {
            for (int j = 0; j <= i; ++j) {
                float dot = 0.0f;
                for (int d = 0; d < d_model; ++d) {
                    dot += cache_Q.at(i, d) * cache_K.at(j, d);
                }
                S.at(i, j) = dot * scale;
            }
        }

        cache_A = softmax(S);
        Tensor C = matmul(cache_A, cache_V);

        // Residual connection 1 (adds into unnormalized X0)
        cache_X1 = add_tensors(X0, C);

        // --- Stage B: Pre-RMSNorm + Multiplication-Free BitNet FFN ---
        cache_X1_norm = rmsnorm(cache_X1, rms2_gamma);
        cache_W1_bit = use_prequantized_ffn ? prequant_W1_bit : BitTensor::from_float(W1_fp32);
        cache_W2_bit = use_prequantized_ffn ? prequant_W2_bit : BitTensor::from_float(W2_fp32);


        cache_H_pre = bit_matmul(cache_X1_norm, cache_W1_bit);
        cache_H = relu(cache_H_pre);
        Tensor F = bit_matmul(cache_H, cache_W2_bit);

        // Residual connection 2 (adds into unnormalized X1)
        return add_tensors(cache_X1, F);
    }

    // BACKWARD PASS: Analytical gradients + L2 norm clipping + weight update
    Tensor backward(const Tensor& dX2, float lr, float max_grad_norm = 1.0f) {
        int T = cache_X0.rows;
        float scale = 1.0f / std::sqrt(static_cast<float>(d_model));

        // --- Stage B Backward: BitNet FFN + Pre-RMSNorm 2 ---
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
        Tensor dX1_norm = matmul(dH_pre, transpose(W1_eff));
        Tensor dW1 = matmul(transpose(cache_X1_norm), dH_pre);

        Tensor d_rms2_gamma(1, d_model, 0.0f);
        dX1 = add_tensors(dX1, rmsnorm_backward(dX1_norm, cache_X1, rms2_gamma, d_rms2_gamma));

        // --- Stage A Backward: Causal Self-Attention + Inverse RoPE + Pre-RMSNorm 1 ---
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

        Tensor dQ = apply_rope(dQ_rot, true);
        Tensor dK = apply_rope(dK_rot, true);

        Tensor dWq = matmul(transpose(cache_X0_norm), dQ);
        Tensor dWk = matmul(transpose(cache_X0_norm), dK);
        Tensor dWv = matmul(transpose(cache_X0_norm), dV);

        Tensor dX0_norm = add_tensors(
            matmul(dQ, transpose(Wq)),
            add_tensors(matmul(dK, transpose(Wk)), matmul(dV, transpose(Wv)))
        );

        Tensor d_rms1_gamma(1, d_model, 0.0f);
        dX0 = add_tensors(dX0, rmsnorm_backward(dX0_norm, cache_X0, rms1_gamma, d_rms1_gamma));

        // --- Global L2 Gradient Norm Clipping ---
        if (max_grad_norm > 0.0f) {
            double sq_norm = 0.0;
            for (const Tensor* g : {&dWq, &dWk, &dWv, &dW1, &dW2, &d_rms1_gamma, &d_rms2_gamma}) {
                for (float v : g->data) sq_norm += static_cast<double>(v) * v;
            }
            float grad_norm = static_cast<float>(std::sqrt(sq_norm));
            if (grad_norm > max_grad_norm) {
                float clip_scale = max_grad_norm / grad_norm;
                for (Tensor* g : {&dWq, &dWk, &dWv, &dW1, &dW2, &d_rms1_gamma, &d_rms2_gamma}) {
                    for (float& v : g->data) v *= clip_scale;
                }
            }
        }

        use_prequantized_ffn = false;

        sgd_step(Wq, dWq, lr, false);
        sgd_step(Wk, dWk, lr, false);
        sgd_step(Wv, dWv, lr, false);
        sgd_step(W1_fp32, dW1, lr, true);
        sgd_step(W2_fp32, dW2, lr, true);
        sgd_step(rms1_gamma, d_rms1_gamma, lr, false);
        sgd_step(rms2_gamma, d_rms2_gamma, lr, false);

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
