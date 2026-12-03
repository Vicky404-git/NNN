#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include <string>      
#include <vector>
#include "bitlinear.hpp"
#include "bitnet.hpp"
#include "nv_viz.hpp"  
#include "tensor.hpp"

// Universal NNN Core Backbone: Pre-RMSNorm + RoPE BitLinear Attention + SubLN BitLinear FFN
struct NNNCore {
    int d_model;
    int hidden_dim;

    // 1. Pre-Attention RMSNorm scale
    Tensor rms1_gamma;

    // 2. BitLinear Causal Self-Attention projections (int8 activations + 1.58-bit weights)
    BitLinear attn_q;
    BitLinear attn_k;
    BitLinear attn_v;

    // 3. BitLinear Feed-Forward Network (built-in SubLN + int8 activations + 1.58-bit weights)
    BitLinear ffn_w1;
    BitLinear ffn_w2;

    // Cached tensors exposed for viz.hpp and debugging
    Tensor Wv;
    Tensor cache_X0, cache_X0_norm, cache_Q, cache_K, cache_V, cache_A;
    Tensor cache_X1, cache_H_pre, cache_H;
    BitTensor cache_W1_bit, cache_W2_bit;

    NNNCore(int d_model_, int hidden_dim_, unsigned int seed = 42)
        : d_model(d_model_),
          hidden_dim(hidden_dim_),
          rms1_gamma(1, d_model_, 1.0f),
          attn_q(d_model_, d_model_, false, 0.15f, seed + 1),
          attn_k(d_model_, d_model_, false, 0.15f, seed + 2),
          attn_v(d_model_, d_model_, false, 0.15f, seed + 3),
          ffn_w1(d_model_, hidden_dim_, true, 0.25f, seed + 4),
          ffn_w2(hidden_dim_, d_model_, true, 0.25f, seed + 5),
          Wv(attn_v.W_fp32) {
        assert(d_model_ % 2 == 0 && "d_model must be even for Rotary Position Embeddings (RoPE)!");
    }
    
    void set_quantize(bool q) {
        attn_q.quantize = q;
        attn_k.quantize = q;
        attn_v.quantize = q;
        ffn_w1.quantize = q;
        ffn_w2.quantize = q;
    }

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

    Tensor forward(
        const Tensor& X0,
        const std::vector<std::string>& window_tokens = {},
        int step = 0,
        nv_viz::TraceReport* report = nullptr) {
        int T = X0.rows;
        cache_X0 = X0;

        // --- Stage A: Pre-RMSNorm + BitLinear Causal Self-Attention with RoPE ---
        cache_X0_norm = rmsnorm(X0, rms1_gamma);
        Tensor Q_raw = attn_q.forward(cache_X0_norm);
        Tensor K_raw = attn_k.forward(cache_X0_norm);
        cache_Q = apply_rope(Q_raw, false);
        cache_K = apply_rope(K_raw, false);
        cache_V = attn_v.forward(cache_X0_norm);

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

        // Option A: export large T x T attention heatmaps to SVG instead of terminal ASCII
        if (report != nullptr && T > 12) {
            std::vector<std::vector<float>> attn_mat(T, std::vector<float>(T, 0.0f));
            for (int i = 0; i < T; ++i) {
                for (int j = 0; j <= i; ++j) {
                    attn_mat[i][j] = cache_A.at(i, j);
                }
            }
            report->save_heatmap(
                "attn_step_" + std::to_string(step),
                "Causal Attention (Step " + std::to_string(step) + ")",
                attn_mat,
                window_tokens,
                window_tokens
            );
        }

        Tensor C = matmul(cache_A, cache_V);
        cache_X1 = add_tensors(X0, C);

        // --- Stage B: SubLN + Multiplication-Free BitLinear FFN ---
        cache_H_pre = ffn_w1.forward(cache_X1);
        cache_H = relu(cache_H_pre);
        Tensor F = ffn_w2.forward(cache_H);

        cache_W1_bit = ffn_w1.W_bit;
        cache_W2_bit = ffn_w2.W_bit;
        Wv = attn_v.W_fp32;

        return add_tensors(cache_X1, F);
    }

    Tensor backward(const Tensor& dX2, float lr, float max_grad_norm = 1.0f) {
        int T = cache_X0.rows;
        float scale = 1.0f / std::sqrt(static_cast<float>(d_model));

        // --- Stage B Backward: BitLinear FFN ---
        Tensor dF = dX2;
        Tensor dX1 = dX2;

        BitLinearGrads g_w2, g_w1;
        Tensor dH = ffn_w2.backward(dF, g_w2);

        Tensor dH_pre(T, hidden_dim, 0.0f);
        for (size_t i = 0; i < dH.data.size(); ++i) {
            dH_pre.data[i] = (cache_H_pre.data[i] > 0.0f) ? dH.data[i] : 0.0f;
        }

        dX1 = add_tensors(dX1, ffn_w1.backward(dH_pre, g_w1));

        // --- Stage A Backward: Causal Self-Attention + Inverse RoPE + BitLinear Q/K/V ---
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

        BitLinearGrads g_q, g_k, g_v;
        Tensor dX0_norm = add_tensors(
            attn_q.backward(dQ, g_q),
            add_tensors(attn_k.backward(dK, g_k), attn_v.backward(dV, g_v))
        );

        Tensor d_rms1_gamma(1, d_model, 0.0f);
        dX0 = add_tensors(dX0, rmsnorm_backward(dX0_norm, cache_X0, rms1_gamma, d_rms1_gamma));

        // --- Global L2 Gradient Norm Clipping ---
        if (max_grad_norm > 0.0f) {
            double sq_norm = 0.0;
            for (const Tensor* g : {&g_q.dW, &g_k.dW, &g_v.dW, &g_w1.dW, &g_w2.dW,
                                    &g_w1.d_norm_gamma, &g_w2.d_norm_gamma, &d_rms1_gamma}) {
                for (float v : g->data) sq_norm += static_cast<double>(v) * v;
            }
            float grad_norm = static_cast<float>(std::sqrt(sq_norm));
            if (grad_norm > max_grad_norm) {
                float clip_scale = max_grad_norm / grad_norm;
                for (Tensor* g : {&g_q.dW, &g_k.dW, &g_v.dW, &g_w1.dW, &g_w2.dW,
                                  &g_w1.d_norm_gamma, &g_w2.d_norm_gamma, &d_rms1_gamma}) {
                    for (float& v : g->data) v *= clip_scale;
                }
            }
        }

        attn_q.step(g_q, lr, true);
        attn_k.step(g_k, lr, true);
        attn_v.step(g_v, lr, true);
        ffn_w1.step(g_w1, lr, true);
        ffn_w2.step(g_w2, lr, true);
        for (size_t i = 0; i < rms1_gamma.data.size(); ++i) {
            rms1_gamma.data[i] -= lr * d_rms1_gamma.data[i];
        }

        return dX0;
    }

private:
    static Tensor add_tensors(const Tensor& A, const Tensor& B) {
        Tensor out(A.rows, A.cols);
        for (size_t i = 0; i < A.data.size(); ++i) out.data[i] = A.data[i] + B.data[i];
        return out;
    }
};
