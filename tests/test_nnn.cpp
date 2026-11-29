#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>
#include "bitnet.hpp"
#include "core.hpp"
#include "tensor.hpp"
#include "tokenizer.hpp"
#include "checkpoint.hpp"

static int tests_passed = 0;
static int tests_failed = 0;

#define EXPECT_TRUE(cond, msg)                                                     \
    do {                                                                           \
        if (cond) {                                                                \
            tests_passed++;                                                        \
        } else {                                                                   \
            tests_failed++;                                                        \
            std::cerr << "\033[31m[FAIL]\033[0m " << (msg)                         \
                      << " (" << __FILE__ << ":" << __LINE__ << ")\n";             \
        }                                                                          \
    } while (0)

#define EXPECT_NEAR(a, b, tol, msg)                                                \
    do {                                                                           \
        float diff = std::abs((a) - (b));                                          \
        if (diff <= (tol)) {                                                       \
            tests_passed++;                                                        \
        } else {                                                                   \
            tests_failed++;                                                        \
            std::cerr << "\033[31m[FAIL]\033[0m " << (msg)                         \
                      << " | got=" << (a) << " expected=" << (b)                   \
                      << " diff=" << diff << "\n";                                 \
        }                                                                          \
    } while (0)

// 1. TENSOR ENGINE TESTS
void test_tensor_ops() {
    std::cout << "Running test_tensor_ops...\n";

    // Hand-calculated 2x3 * 3x2 matmul
    Tensor A(2, 3);
    A.data = {1.0f, 2.0f, 3.0f,
              4.0f, 5.0f, 6.0f};

    Tensor B(3, 2);
    B.data = {7.0f,  8.0f,
              9.0f,  10.0f,
              11.0f, 12.0f};

    Tensor C = matmul(A, B);
    EXPECT_NEAR(C.at(0, 0), 58.0f,  1e-5f, "matmul(0,0) == 58");
    EXPECT_NEAR(C.at(0, 1), 64.0f,  1e-5f, "matmul(0,1) == 64");
    EXPECT_NEAR(C.at(1, 0), 139.0f, 1e-5f, "matmul(1,0) == 139");
    EXPECT_NEAR(C.at(1, 1), 154.0f, 1e-5f, "matmul(1,1) == 154");

    Tensor AT = transpose(A);
    EXPECT_TRUE(AT.rows == 3 && AT.cols == 2, "transpose dimensions");
    EXPECT_NEAR(AT.at(2, 1), 6.0f, 1e-5f, "transpose element (2,1)");

    // Safe Softmax overflow & sum-to-1 check
    Tensor logits(1, 3);
    logits.data = {1000.0f, 1001.0f, 999.0f};
    Tensor probs = softmax(logits);
    float sum = probs.at(0, 0) + probs.at(0, 1) + probs.at(0, 2);
    EXPECT_NEAR(sum, 1.0f, 1e-5f, "softmax row sums to 1.0 without NaN/Inf");
    EXPECT_TRUE(probs.at(0, 1) > probs.at(0, 0) && probs.at(0, 0) > probs.at(0, 2),
                "softmax preserves ordering");
}

// 2. BITNET 2-BIT PACKING & BIT_MATMUL TESTS
void test_bitnet_ops() {
    std::cout << "Running test_bitnet_ops...\n";

    // Test packing/unpacking across multiple bytes (9 elements = 3 bytes)
    BitTensor packed_test(3, 3);
    int8_t pattern[9] = {-1, 0, 1, 1, -1, 0, 0, 1, -1};
    for (int i = 0; i < 9; ++i) packed_test.set_trit(i, pattern[i]);

    bool pack_ok = true;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            if (packed_test.get_trit(r, c) != pattern[r * 3 + c]) pack_ok = false;
        }
    }
    EXPECT_TRUE(pack_ok, "2-bit trit packing/unpacking across byte boundaries");

    // Verify bit_matmul == float matmul with dequantized ternary weights
    Tensor X(3, 5);
    Tensor W_fp(5, 4);
    X.fill_random(0.8f, 11);
    W_fp.fill_random(0.6f, 22);

    BitTensor W_bit = BitTensor::from_float(W_fp);
    Tensor C_bit = bit_matmul(X, W_bit);

    Tensor W_dequant(5, 4);
    for (int r = 0; r < 5; ++r) {
        for (int c = 0; c < 4; ++c) {
            W_dequant.at(r, c) = static_cast<float>(W_bit.get_trit(r, c)) * W_bit.scale;
        }
    }
    Tensor C_ref = matmul(X, W_dequant);

    float max_err = 0.0f;
    for (size_t i = 0; i < C_bit.data.size(); ++i) {
        max_err = std::max(max_err, std::abs(C_bit.data[i] - C_ref.data[i]));
    }
    EXPECT_NEAR(max_err, 0.0f, 1e-5f, "bit_matmul matches float reference matmul");
}

// 3. BPE TOKENIZER ROUND-TRIP TESTS
void test_tokenizer() {
    std::cout << "Running test_tokenizer...\n";

    BPETokenizer tok;
    std::string train_txt = "aaabdaaabac\nhello world! neural network 123.";
    tok.train(train_txt, 10);

    std::vector<std::string> samples = {
        "aaabdaaabac",
        "hello world!\nneural network 123.",
        "unseen symbols: @#$%^&*()_+-=[]{}|;':\",./<>?",
        "utf8 check: Neurvana 🔥🚀"
    };

    for (const auto& s : samples) {
        auto ids = tok.encode(s);
        std::string decoded = tok.decode(ids);
        EXPECT_TRUE(decoded == s, "BPE round-trip exact match: " + s);
    }
}

// 4. CAUSAL ATTENTION & NUMERICAL GRADIENT CHECK
void test_core_gradients_and_causality() {
    std::cout << "Running test_core_gradients_and_causality...\n";

    const int T = 4;
    const int D = 6;
    const int H = 12;

    NNNCore core(D, H, 99);
    Tensor X0(T, D);
    X0.fill_random(0.5f, 7);

    Tensor Y0 = core.forward(X0);

    // Check 4a: Attention rows sum to 1.0 and future mask is strictly 0
    for (int i = 0; i < T; ++i) {
        float row_sum = 0.0f;
        for (int j = 0; j < T; ++j) {
            if (j > i) {
                EXPECT_NEAR(core.cache_A.at(i, j), 0.0f, 1e-6f, "future attention masked to 0");
            }
            row_sum += core.cache_A.at(i, j);
        }
        EXPECT_NEAR(row_sum, 1.0f, 1e-5f, "attention row sums to 1.0");
    }

    // Check 4b: Perturbing future token (row 3) must NOT alter outputs at rows 0..2
    Tensor X0_future_changed = X0;
    for (int d = 0; d < D; ++d) X0_future_changed.at(T - 1, d) += 5.0f;
    Tensor Y0_changed = core.forward(X0_future_changed);

    float past_diff = 0.0f;
    for (int i = 0; i < T - 1; ++i) {
        for (int d = 0; d < D; ++d) {
            past_diff += std::abs(Y0.at(i, d) - Y0_changed.at(i, d));
        }
    }
    EXPECT_NEAR(past_diff, 0.0f, 1e-6f, "causal isolation: future tokens cannot leak backward");

    // Check 4c: Central finite-difference gradient verification on Wq, Wv, and X0
    Tensor target(T, D);
    target.fill_random(0.3f, 55);

    auto compute_loss = [&](NNNCore& net, const Tensor& inp) -> float {
        Tensor out = net.forward(inp);
        float loss = 0.0f;
        for (size_t i = 0; i < out.data.size(); ++i) {
            float diff = out.data[i] - target.data[i];
            loss += 0.5f * diff * diff;
        }
        return loss;
    };

    // Analytical backward pass (lr = 1.0f so W_before - W_after == dW)
    NNNCore net_ana = core;
    Tensor out_ana = net_ana.forward(X0);
    Tensor dOut(T, D);
    for (size_t i = 0; i < out_ana.data.size(); ++i) {
        dOut.data[i] = out_ana.data[i] - target.data[i];
    }
    Tensor dX0_ana = net_ana.backward(dOut, 1.0f, 0.0f);

    const float eps = 1e-3f;

    // Verify dWq
    for (int r = 0; r < D; ++r) {
        for (int c = 0; c < D; ++c) {
            NNNCore net_p = core;
            NNNCore net_m = core;
            net_p.Wq.at(r, c) += eps;
            net_m.Wq.at(r, c) -= eps;
            float num_grad = (compute_loss(net_p, X0) - compute_loss(net_m, X0)) / (2.0f * eps);
            float ana_grad = core.Wq.at(r, c) - net_ana.Wq.at(r, c);
            EXPECT_NEAR(ana_grad, num_grad, 2e-3f, "dWq analytical vs numerical gradient");
        }
    }

    // Verify dWv
    for (int r = 0; r < D; ++r) {
        for (int c = 0; c < D; ++c) {
            NNNCore net_p = core;
            NNNCore net_m = core;
            net_p.Wv.at(r, c) += eps;
            net_m.Wv.at(r, c) -= eps;
            float num_grad = (compute_loss(net_p, X0) - compute_loss(net_m, X0)) / (2.0f * eps);
            float ana_grad = core.Wv.at(r, c) - net_ana.Wv.at(r, c);
            EXPECT_NEAR(ana_grad, num_grad, 2e-3f, "dWv analytical vs numerical gradient");
        }
    }

    // Verify dX0 (propagated through BOTH Attention + BitNet FFN branches)
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < D; ++d) {
            Tensor Xp = X0;
            Tensor Xm = X0;
            Xp.at(t, d) += eps;
            Xm.at(t, d) -= eps;
            NNNCore net_p = core;
            NNNCore net_m = core;
            float num_grad = (compute_loss(net_p, Xp) - compute_loss(net_m, Xm)) / (2.0f * eps);
            EXPECT_NEAR(dX0_ana.at(t, d), num_grad, 2e-3f, "dX0 analytical vs numerical gradient");
        }
    }
    // Check 4d: RoPE Relative Position Invariance: dot(R_m q, R_n k) == dot(R_{m+5} q, R_{n+5} k)
    Tensor Q_sample(8, D);
    Tensor K_sample(8, D);
    Q_sample.fill_random(0.7f, 123);
    K_sample.fill_random(0.7f, 456);
    // Copy row 1 -> row 6 and row 0 -> row 5 (same relative offset: 1 - 0 == 6 - 5 == 1)
    for (int d = 0; d < D; ++d) {
        Q_sample.at(6, d) = Q_sample.at(1, d);
        K_sample.at(5, d) = K_sample.at(0, d);
    }
    Tensor Q_rope = NNNCore::apply_rope(Q_sample, false);
    Tensor K_rope = NNNCore::apply_rope(K_sample, false);

    float dot_1_0 = 0.0f, dot_6_5 = 0.0f;
    for (int d = 0; d < D; ++d) {
        dot_1_0 += Q_rope.at(1, d) * K_rope.at(0, d);
        dot_6_5 += Q_rope.at(6, d) * K_rope.at(5, d);
    }
    EXPECT_NEAR(dot_1_0, dot_6_5, 1e-5f, "RoPE dot product depends only on relative token distance");
}

// 5. RMSNORM GRADIENT, L2 CLIPPING & TOP-K SAMPLING TESTS
void test_rmsnorm_and_sampling() {
    std::cout << "Running test_rmsnorm_and_sampling...\n";

    Tensor X(2, 4);
    X.data = {0.5f, -1.2f, 2.0f, -0.3f,
              1.1f,  0.4f, -0.8f, 1.5f};
    Tensor gamma(1, 4);
    gamma.data = {1.2f, 0.8f, 1.5f, 0.9f};

    Tensor dY(2, 4);
    dY.data = {0.3f, -0.5f, 0.7f, 0.2f,
              -0.4f, 0.6f, -0.1f, 0.8f};

    Tensor dgamma_ana(1, 4, 0.0f);
    Tensor dX_ana = rmsnorm_backward(dY, X, gamma, dgamma_ana);

    const float eps = 1e-3f;
    auto loss_fn = [&](const Tensor& Xin, const Tensor& gin) -> float {
        Tensor Y = rmsnorm(Xin, gin);
        float s = 0.0f;
        for (size_t i = 0; i < Y.data.size(); ++i) s += dY.data[i] * Y.data[i];
        return s;
    };

    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 4; ++c) {
            Tensor Xp = X, Xm = X;
            Xp.at(r, c) += eps;
            Xm.at(r, c) -= eps;
            float num = (loss_fn(Xp, gamma) - loss_fn(Xm, gamma)) / (2.0f * eps);
            EXPECT_NEAR(dX_ana.at(r, c), num, 1e-3f, "rmsnorm dX analytical vs numerical");
        }
    }

    for (int c = 0; c < 4; ++c) {
        Tensor gp = gamma, gm = gamma;
        gp.at(0, c) += eps;
        gm.at(0, c) -= eps;
        float num = (loss_fn(X, gp) - loss_fn(X, gm)) / (2.0f * eps);
        EXPECT_NEAR(dgamma_ana.at(0, c), num, 1e-3f, "rmsnorm dgamma analytical vs numerical");
    }

// Verify Top-K strictly samples from top-2 indices only
    Tensor logits(1, 5);
    logits.data = {-10.0f, 3.0f, -8.0f, 2.5f, -9.0f}; // Top-2 indices: 1 and 3
    std::mt19937 rng(7);
    bool only_top2 = true;
    for (int i = 0; i < 50; ++i) {
        int picked = sample_top_k(logits, 0, 0.8f, 2, rng);
        if (picked != 1 && picked != 3) only_top2 = false;
    }
    EXPECT_TRUE(only_top2, "sample_top_k restricts picks strictly to top-K candidates");

    // Verify L2 gradient clipping caps total parameter step norm to <= max_grad_norm
    NNNCore base_net(4, 8, 12);
    NNNCore clip_net = base_net;
    Tensor clip_in(2, 4);
    clip_in.fill_random(2.0f, 3);
    clip_net.forward(clip_in);
    Tensor huge_grad(2, 4, 50.0f);
    clip_net.backward(huge_grad, 1.0f, 0.5f);

    double sq_step = 0.0;
    auto accum_diff = [&](const Tensor& a, const Tensor& b) {
        for (size_t i = 0; i < a.data.size(); ++i) {
            double d = static_cast<double>(a.data[i]) - static_cast<double>(b.data[i]);
            sq_step += d * d;
        }
    };
    accum_diff(base_net.Wq, clip_net.Wq);
    accum_diff(base_net.Wk, clip_net.Wk);
    accum_diff(base_net.Wv, clip_net.Wv);
    accum_diff(base_net.W1_fp32, clip_net.W1_fp32);
    accum_diff(base_net.W2_fp32, clip_net.W2_fp32);
    accum_diff(base_net.rms1_gamma, clip_net.rms1_gamma);
    accum_diff(base_net.rms2_gamma, clip_net.rms2_gamma);
    EXPECT_TRUE(std::sqrt(sq_step) <= 0.5001, "L2 gradient clipping bounds total update norm");
}

// 6. BINARY .NNN CHECKPOINT ROUND-TRIP TESTS
void test_checkpoint() {
    std::cout << "Running test_checkpoint...\n";

    BPETokenizer tok;
    tok.train("the neural network learns patterns", 8);
    NNNCore c1(8, 16, 77);
    Tensor W_tok(static_cast<int>(tok.vocab.size()), 8, 0.2f);
    Tensor W_head(8, static_cast<int>(tok.vocab.size()), -0.1f);
    Tensor b_head(1, static_cast<int>(tok.vocab.size()), 0.05f);
    Tensor X(3, 8);
    X.fill_random(0.4f, 5);
    Tensor Y1 = c1.forward(X);

    EXPECT_TRUE(ckpt::save("/tmp/test_neurvana.nnn", tok, W_tok, W_head, b_head, c1),
                "checkpoint save succeeds");
    NNNCheckpoint loaded = ckpt::load("/tmp/test_neurvana.nnn");
    Tensor Y2 = loaded.core.forward(X);
    float max_diff = 0.0f;
    for (size_t i = 0; i < Y1.data.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(Y1.data[i] - Y2.data[i]));
    }
    EXPECT_NEAR(max_diff, 0.0f, 1e-5f, "loaded .nnn produces identical forward output");
}

int main() {
    test_tensor_ops();
    test_bitnet_ops();
    test_tokenizer();
    test_core_gradients_and_causality();
    test_rmsnorm_and_sampling();
    test_checkpoint();

    std::cout << "\n========================================\n";
    std::cout << "Passed: \033[32m" << tests_passed << "\033[0m | "
              << "Failed: " << (tests_failed > 0 ? "\033[31m" : "\033[32m")
              << tests_failed << "\033[0m\n";
    std::cout << "========================================\n";

    return tests_failed == 0 ? 0 : 1;
}
