#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "bitnet.hpp"
#include "tensor.hpp"

using VV = std::vector<std::vector<float>>;

static VV vv_matmul_ijk(const VV& A, const VV& B) {
    int M = static_cast<int>(A.size());
    int K = static_cast<int>(B.size());
    int N = static_cast<int>(B[0].size());
    VV C(M, std::vector<float>(N, 0.0f));
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += A[i][k] * B[k][j];
            }
            C[i][j] = sum;
        }
    }
    return C;
}

static VV vv_matmul_ikj(const VV& A, const VV& B) {
    int M = static_cast<int>(A.size());
    int K = static_cast<int>(B.size());
    int N = static_cast<int>(B[0].size());
    VV C(M, std::vector<float>(N, 0.0f));
    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {
            float a_ik = A[i][k];
            for (int j = 0; j < N; ++j) {
                C[i][j] += a_ik * B[k][j];
            }
        }
    }
    return C;
}

template <typename Fn>
static double median_ms(Fn&& fn, int warmup = 5, int iters = 25) {
    for (int w = 0; w < warmup; ++w) {
        auto sink = fn();
        asm volatile("" : : "g"(sink) : "memory");
    }
    std::vector<double> times;
    times.reserve(iters);
    for (int it = 0; it < iters; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        auto sink = fn();
        asm volatile("" : : "g"(sink) : "memory");
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        times.push_back(ms);
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

static std::string read_peak_rss() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) return line.substr(6);
    }
    return "N/A";
}

int main() {
    std::cout << "=== NEURVANA CPU KERNEL BENCHMARK (Median of 25 runs, 5 warmups) ===\n";
#if defined(__clang__)
    std::cout << "Compiler: Clang " << __clang_major__ << "." << __clang_minor__ << "\n";
#elif defined(__GNUC__)
    std::cout << "Compiler: GCC " << __GNUC__ << "." << __GNUC_MINOR__ << "\n";
#endif
    std::cout << "ISA flags: "
#ifdef __AVX2__
              << "AVX2 "
#endif
#ifdef __FMA__
              << "FMA "
#endif
#ifdef __SSE4_2__
              << "SSE4.2 "
#endif
              << "\n\n";

    std::cout << std::left
              << std::setw(10) << "Size"
              << std::setw(14) << "VV i-j-k(ms)"
              << std::setw(14) << "VV i-k-j(ms)"
              << std::setw(14) << "Flat i-k-j"
              << std::setw(14) << "BitMatmul"
              << std::setw(12) << "MaxDiff"
              << "W_mem (FP32 -> 2-bit)\n";
    std::cout << std::string(96, '-') << "\n";

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (int N : {64, 128, 256, 512}) {
        Tensor A(N, N), B(N, N);
        VV Av(N, std::vector<float>(N)), Bv(N, std::vector<float>(N));
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                float va = dist(rng);
                float vb = dist(rng);
                A.at(i, j) = Av[i][j] = va;
                B.at(i, j) = Bv[i][j] = vb;
            }
        }
        BitTensor W_bit = BitTensor::from_float(B);

        // Correctness check between VV i-k-j and Flat i-k-j
        VV ref = vv_matmul_ikj(Av, Bv);
        Tensor flat = matmul(A, B);
        float max_diff = 0.0f;
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                max_diff = std::max(max_diff, std::abs(ref[i][j] - flat.at(i, j)));
            }
        }

        double t_vv_ijk = median_ms([&]() { return vv_matmul_ijk(Av, Bv); });
        double t_vv_ikj = median_ms([&]() { return vv_matmul_ikj(Av, Bv); });
        double t_flat   = median_ms([&]() { return matmul(A, B); });
        double t_bit    = median_ms([&]() { return bit_matmul(A, W_bit); });

        size_t fp32_bytes = static_cast<size_t>(N) * N * sizeof(float);
        size_t bit_bytes  = W_bit.memory_bytes();

        std::cout << std::left << std::fixed << std::setprecision(3)
                  << std::setw(10) << (std::to_string(N) + "x" + std::to_string(N))
                  << std::setw(14) << t_vv_ijk
                  << std::setw(14) << t_vv_ikj
                  << std::setw(14) << t_flat
                  << std::setw(14) << t_bit
                  << std::scientific << std::setprecision(1) << std::setw(12) << max_diff
                  << fp32_bytes << " B -> " << bit_bytes << " B\n";
    }

    std::cout << "\nPeak RSS:" << read_peak_rss() << "\n";
    return 0;
}
