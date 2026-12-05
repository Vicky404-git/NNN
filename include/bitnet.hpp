#pragma once
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>
#include "tensor.hpp"

// Compile-time 256-entry lookup table: decodes 1 packed byte -> 4 ternary trits {-1, 0, +1}
struct TritLut {
    int8_t table[256][4];
    constexpr TritLut() : table{} {
        for (int b = 0; b < 256; ++b) {
            for (int s = 0; s < 4; ++s) {
                uint8_t code = static_cast<uint8_t>((b >> (s * 2)) & 0b11);
                table[b][s] = (code == 0b01) ? 1 : ((code == 0b10) ? -1 : 0);
            }
        }
    }
};

inline constexpr TritLut TRIT_LUT{};

// Custom 2-bit packed ternary tensor: stores 4 weights {-1, 0, +1} per byte (16x smaller than float)
struct BitTensor {
    int rows;
    int cols;
    float scale;                 // Average magnitude (gamma) of original float weights
    std::vector<uint8_t> packed; // 4 weights per byte (2 bits each: 00=0, 01=+1, 10=-1)

    BitTensor(int r = 0, int c = 0)
        : rows(r), cols(c), scale(1.0f), packed((r * c + 3) / 4, 0) {}

    inline void set_trit(int idx, int8_t val) {
        uint8_t code = (val == 1) ? 0b01 : (val == -1 ? 0b10 : 0b00);
        int byte_idx = idx >> 2;
        int shift = (idx & 3) << 1;
        packed[byte_idx] &= ~(0b11 << shift);
        packed[byte_idx] |= (code << shift);
    }

    inline int8_t get_trit(int r, int c) const {
        int idx = r * cols + c;
        uint8_t code = (packed[idx >> 2] >> ((idx & 3) << 1)) & 0b11;
        if (code == 0b01) return 1;
        if (code == 0b10) return -1;
        return 0;
    }

    static BitTensor from_float(const Tensor& W) {
        BitTensor B(W.rows, W.cols);
        if (W.data.empty()) return B;

        double abs_sum = 0.0;
        for (float v : W.data) {
            abs_sum += std::abs(v);
        }
        float gamma = static_cast<float>(abs_sum / W.data.size());
        if (gamma < 1e-8f) gamma = 1.0f;
        B.scale = gamma;

        for (size_t i = 0; i < W.data.size(); ++i) {
            float scaled = W.data[i] / gamma;
            int8_t trit = 0;
            if (scaled >= 0.5f) trit = 1;
            else if (scaled <= -0.5f) trit = -1;
            B.set_trit(static_cast<int>(i), trit);
        }
        return B;
    }

    size_t memory_bytes() const {
        return packed.size() * sizeof(uint8_t) + sizeof(scale);
    }

    void print(const std::string& label = "") const {
        if (!label.empty()) {
            std::cout << label << " (" << rows << "x" << cols
                      << ", scale=" << std::fixed << std::setprecision(4) << scale
                      << ", mem=" << memory_bytes() << " B):\n";
        }
        for (int i = 0; i < rows; ++i) {
            std::cout << "  [ ";
            for (int j = 0; j < cols; ++j) {
                int8_t t = get_trit(i, j);
                if (t == 1) std::cout << " +1 ";
                else if (t == -1) std::cout << " -1 ";
                else std::cout << "  0 ";
            }
            std::cout << "]\n";
        }
    }
};

// BRANCHLESS 4-TRIT LUT MATMUL: Decodes 1 byte -> 4 trits per step for SIMD vectorization
inline Tensor bit_matmul(const Tensor& X, const BitTensor& W) {
    assert(X.cols == W.rows && "BitMatmul dimension mismatch!");
    Tensor C(X.rows, W.cols, 0.0f);

    for (int i = 0; i < X.rows; ++i) {
        float* c_row = &C.data[i * C.cols];

        for (int k = 0; k < X.cols; ++k) {
            float x_ik = X.at(i, k);
            int row_start = k * W.cols;

            if ((row_start & 3) == 0) {
                const uint8_t* w_bytes = &W.packed[row_start >> 2];
                int full_bytes = W.cols >> 2;

                for (int jb = 0; jb < full_bytes; ++jb) {
                    const int8_t* t4 = TRIT_LUT.table[w_bytes[jb]];
                    int j = jb << 2;
                    c_row[j + 0] += x_ik * t4[0];
                    c_row[j + 1] += x_ik * t4[1];
                    c_row[j + 2] += x_ik * t4[2];
                    c_row[j + 3] += x_ik * t4[3];
                }
                for (int j = full_bytes << 2; j < W.cols; ++j) {
                    int8_t w = W.get_trit(k, j);
                    if (w == 1) c_row[j] += x_ik;
                    else if (w == -1) c_row[j] -= x_ik;
                }
            } else {
                for (int j = 0; j < W.cols; ++j) {
                    int8_t w = W.get_trit(k, j);
                    if (w == 1) c_row[j] += x_ik;
                    else if (w == -1) c_row[j] -= x_ik;
                }
            }
        }
    }

    for (float& val : C.data) {
        val *= W.scale;
    }
    return C;
}
