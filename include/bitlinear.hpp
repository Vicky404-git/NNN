#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>
#include "bitnet.hpp"
#include "tensor.hpp"

struct BitLinearGrads {
    Tensor dW;
    Tensor d_norm_gamma;
};

// Full BitNet b1.58 Linear Layer:
// Optional SubLN (RMSNorm) -> Per-Token INT8 AbsMax Activations -> 1.58-bit Packed Ternary Weights
struct BitLinear {
    int in_features;
    int out_features;
    bool use_subln;
    float eps;
    bool quantize = true;
    bool quantize_act =true;

    // Learnable parameters
    Tensor W_fp32;        // [in_features, out_features] master shadow weights
    Tensor norm_gamma;    // [1, in_features] SubLN scale

    // Packed 2-bit ternary weights (4 trits per byte)
    BitTensor W_bit;
    bool use_prequantized = false;

    // Forward cache for STE + SubLN backward
    Tensor cache_X;
    Tensor cache_X_norm;
    std::vector<int8_t> cache_X_q;     // [T * in_features] in [-127, 127]
    std::vector<float> cache_act_max;  // [T] per-token absmax scale

    BitLinear(int in_f, int out_f, bool subln = true, float init_scale = 0.2f,
              unsigned int seed = 42, float eps_ = 1e-5f)
        : in_features(in_f),
          out_features(out_f),
          use_subln(subln),
          eps(eps_),
          W_fp32(in_f, out_f),
          norm_gamma(1, in_f, 1.0f),
          W_bit(in_f, out_f) {
        W_fp32.fill_random(init_scale, seed);
    }

    // Forward: X [T, in_features] -> Y [T, out_features]
    Tensor forward(const Tensor& X) {
        assert(X.cols == in_features && "BitLinear input dimension mismatch!");
        int T = X.rows;
        cache_X = X;
        cache_X_norm = use_subln ? rmsnorm(X, norm_gamma, eps) : X;

        if (!quantize) {
            return matmul(cache_X_norm, W_fp32);
        }

        if (!quantize_act) {
            if (!use_prequantized) {
                W_bit = BitTensor::from_float(W_fp32);
            }
            return bit_matmul(cache_X_norm, W_bit);
        }

        // 1. Per-token symmetric absmax quantization -> int8 [-127, 127]
        cache_X_q.assign(T * in_features, 0);
        cache_act_max.assign(T, 0.0f);
        std::vector<float> dequant_scale(T, 0.0f);

        for (int t = 0; t < T; ++t) {
            float max_abs = 0.0f;
            for (int k = 0; k < in_features; ++k) {
                max_abs = std::max(max_abs, std::abs(cache_X_norm.at(t, k)));
            }
            cache_act_max[t] = max_abs;

            if (max_abs > 1e-8f) {
                float q_scale = 127.0f / max_abs;
                dequant_scale[t] = max_abs / 127.0f;
                for (int k = 0; k < in_features; ++k) {
                    long q = std::lround(cache_X_norm.at(t, k) * q_scale);
                    q = std::max(-127L, std::min(127L, q));
                    cache_X_q[t * in_features + k] = static_cast<int8_t>(q);
                }
            }
        }

        // 2. Quantize fp32 master weights -> 2-bit packed {-1, 0, +1}
        if (!use_prequantized) {
            W_bit = BitTensor::from_float(W_fp32);
        }

        // 3. Multiplication-free int32 add/subtract matmul + rescaling
        Tensor Y(T, out_features, 0.0f);
        std::vector<int32_t> acc(out_features, 0);

        for (int t = 0; t < T; ++t) {
            float row_scale = W_bit.scale * dequant_scale[t];
            if (row_scale == 0.0f) continue;

            std::fill(acc.begin(), acc.end(), 0);
            const int8_t* xq_row = &cache_X_q[t * in_features];

            for (int k = 0; k < in_features; ++k) {
                int32_t x_tk = static_cast<int32_t>(xq_row[k]);
                if (x_tk == 0) continue; // Dynamic activation sparsity skip

                for (int j = 0; j < out_features; ++j) {
                    int8_t w = W_bit.get_trit(k, j);
                    if (w == 1)       acc[j] += x_tk;
                    else if (w == -1) acc[j] -= x_tk;
                }
            }

            float* y_row = &Y.data[t * out_features];
            for (int j = 0; j < out_features; ++j) {
                y_row[j] = static_cast<float>(acc[j]) * row_scale;
            }
        }
        return Y;
    }

    // Backward: computes STE weight/input gradients + SubLN backward without mutating weights yet
    Tensor backward(const Tensor& dY, BitLinearGrads& grads) const {
        assert(dY.rows == cache_X.rows && dY.cols == out_features);
        int T = cache_X.rows;

        grads.d_norm_gamma = Tensor(1, in_features, 0.0f);

        if (!quantize) {
            grads.dW = matmul(transpose(cache_X_norm), dY);
            Tensor dX_norm = matmul(dY, transpose(W_fp32));
            if (use_subln) {
                return rmsnorm_backward(dX_norm, cache_X, norm_gamma, grads.d_norm_gamma, eps);
            }
            return dX_norm;
        }

        // Reconstruct quantized X_hat and W_hat for Straight-Through Estimator (STE)
        Tensor X_hat(T, in_features, 0.0f);
        for (int t = 0; t < T; ++t) {
            float s = cache_act_max[t] / 127.0f;
            for (int k = 0; k < in_features; ++k) {
                X_hat.at(t, k) = static_cast<float>(cache_X_q[t * in_features + k]) * s;
            }
        }

        Tensor W_hat = dequantize_weights();
        grads.dW = matmul(transpose(X_hat), dY);
        Tensor dX_norm = matmul(dY, transpose(W_hat));

        if (use_subln) {
            return rmsnorm_backward(dX_norm, cache_X, norm_gamma, grads.d_norm_gamma, eps);
        }
        return dX_norm;
    }

    void step(const BitLinearGrads& grads, float lr, bool clamp_master = true) {
        use_prequantized = false;
        for (size_t i = 0; i < W_fp32.data.size(); ++i) {
            W_fp32.data[i] -= lr * grads.dW.data[i];
            if (clamp_master) {
                W_fp32.data[i] = std::max(-1.0f, std::min(1.0f, W_fp32.data[i]));
            }
        }
        if (use_subln) {
            for (size_t i = 0; i < norm_gamma.data.size(); ++i) {
                norm_gamma.data[i] -= lr * grads.d_norm_gamma.data[i];
            }
        }
    }

    Tensor dequantize_weights() const {
        Tensor W(in_features, out_features, 0.0f);
        for (int r = 0; r < in_features; ++r) {
            for (int c = 0; c < out_features; ++c) {
                W.at(r, c) = static_cast<float>(W_bit.get_trit(r, c)) * W_bit.scale;
            }
        }
        return W;
    }
};
