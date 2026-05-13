#include <gtest/gtest.h>
#include <daedalus/ops/cpu/fill_ops.h>
#include <daedalus/ops/cpu/binary_ops.h>
#include <daedalus/core/tensor_impl.h>

TEST(BinaryOps, AddCorrectness) {
    auto a = full({4}, 2.0f);
    auto b = full({4}, 3.0f);
    auto c = add(a, b);
    const auto* p = static_cast<const float*>(c.data());
    for (int64_t i = 0; i < c.numel(); ++i)
        EXPECT_FLOAT_EQ(p[i], 5.0f);
}

TEST(BinaryOps, MulCorrectness) {
    auto a = full({4}, 2.0f);
    auto b = full({4}, 3.0f);
    auto c = mul(a, b);
    const auto* p = static_cast<const float*>(c.data());
    for (int64_t i = 0; i < c.numel(); ++i)
        EXPECT_FLOAT_EQ(p[i], 6.0f);
}

TEST(BinaryOps, AddDoesNotMutateInputs) {
    auto a = full({3}, 1.0f);
    auto b = full({3}, 2.0f);
    add(a, b);
    EXPECT_FLOAT_EQ(static_cast<const float*>(a.data())[0], 1.0f);
    EXPECT_FLOAT_EQ(static_cast<const float*>(b.data())[0], 2.0f);
}

TEST(BinaryOps, ShapeMismatch) {
    auto a = zeros({2, 3});
    auto b = zeros({3, 2});
    EXPECT_THROW(add(a, b), std::runtime_error);
    EXPECT_THROW(mul(a, b), std::runtime_error);
}

TEST(BinaryOps, DtypeMismatch) {
    Tensor a(std::make_shared<TensorImpl>(std::vector<int64_t>{3}, DType::Float32, Device{}));
    Tensor b(std::make_shared<TensorImpl>(std::vector<int64_t>{3}, DType::Int32,   Device{}));
    EXPECT_THROW(add(a, b), std::runtime_error);
}

TEST(BinaryOps, Add2D) {
    auto a = full({2, 3}, 1.0f);
    auto b = full({2, 3}, 1.0f);
    auto c = add(a, b);
    EXPECT_EQ(c.shape(), (std::vector<int64_t>{2, 3}));
    const auto* p = static_cast<const float*>(c.data());
    for (int64_t i = 0; i < c.numel(); ++i)
        EXPECT_FLOAT_EQ(p[i], 2.0f);
}

// [2,3] + [3]  →  right-aligned broadcast, output [2,3]
TEST(BinaryOps, BroadcastAdd_2x3_plus_3) {
    auto a = full({2, 3}, 10.0f);
    auto b = full({3},    2.0f);
    auto c = add(a, b);
    EXPECT_EQ(c.shape(), (std::vector<int64_t>{2, 3}));
    const auto* p = static_cast<const float*>(c.data());
    for (int64_t i = 0; i < c.numel(); ++i)
        EXPECT_FLOAT_EQ(p[i], 12.0f);
}

TEST(BinaryOps, BroadcastMul_2x3_plus_3) {
    auto a = full({2, 3}, 3.0f);
    auto b = full({3},    4.0f);
    auto c = mul(a, b);
    EXPECT_EQ(c.shape(), (std::vector<int64_t>{2, 3}));
    const auto* p = static_cast<const float*>(c.data());
    for (int64_t i = 0; i < c.numel(); ++i)
        EXPECT_FLOAT_EQ(p[i], 12.0f);
}

// [2,3] + [1,3]  →  broadcast along dim 0, output [2,3]
TEST(BinaryOps, BroadcastAdd_2x3_plus_1x3) {
    auto a = full({2, 3}, 5.0f);
    auto b = full({1, 3}, 1.0f);
    auto c = add(a, b);
    EXPECT_EQ(c.shape(), (std::vector<int64_t>{2, 3}));
    const auto* p = static_cast<const float*>(c.data());
    for (int64_t i = 0; i < c.numel(); ++i)
        EXPECT_FLOAT_EQ(p[i], 6.0f);
}

TEST(BinaryOps, BroadcastMul_2x3_plus_1x3) {
    auto a = full({2, 3}, 5.0f);
    auto b = full({1, 3}, 2.0f);
    auto c = mul(a, b);
    EXPECT_EQ(c.shape(), (std::vector<int64_t>{2, 3}));
    const auto* p = static_cast<const float*>(c.data());
    for (int64_t i = 0; i < c.numel(); ++i)
        EXPECT_FLOAT_EQ(p[i], 10.0f);
}

// [2,3] + [2,1]  →  broadcast along dim 1, output [2,3]
TEST(BinaryOps, BroadcastAdd_2x3_plus_2x1) {
    auto a = full({2, 3}, 7.0f);
    auto b = full({2, 1}, 3.0f);
    auto c = add(a, b);
    EXPECT_EQ(c.shape(), (std::vector<int64_t>{2, 3}));
    const auto* p = static_cast<const float*>(c.data());
    for (int64_t i = 0; i < c.numel(); ++i)
        EXPECT_FLOAT_EQ(p[i], 10.0f);
}

TEST(BinaryOps, BroadcastMul_2x3_plus_2x1) {
    auto a = full({2, 3}, 4.0f);
    auto b = full({2, 1}, 3.0f);
    auto c = mul(a, b);
    EXPECT_EQ(c.shape(), (std::vector<int64_t>{2, 3}));
    const auto* p = static_cast<const float*>(c.data());
    for (int64_t i = 0; i < c.numel(); ++i)
        EXPECT_FLOAT_EQ(p[i], 12.0f);
}

// Incompatible shapes must throw.
TEST(BinaryOps, BroadcastMismatchThrows) {
    auto a = full({2, 3}, 1.0f);
    auto b = full({4},    1.0f);   // 3 vs 4 is not broadcastable
    EXPECT_THROW(add(a, b), std::runtime_error);
    EXPECT_THROW(mul(a, b), std::runtime_error);
}
