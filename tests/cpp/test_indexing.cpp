#include <gtest/gtest.h>
#include <daedalus/ops/cpu/fill_ops.h>
#include <daedalus/ops/cpu/binary_ops.h>
#include <daedalus/ops/cpu/shape_ops.h>
#include <daedalus/core/tensor_impl.h>

// ---- operator[] ----

TEST(Indexing, Index1D) {
    auto t = full({4}, 0.0f);
    auto* p = static_cast<float*>(t.data());
    p[0] = 10.f; p[1] = 20.f; p[2] = 30.f; p[3] = 40.f;

    auto elem = t[2];
    EXPECT_EQ(elem.ndim(), 0);
    EXPECT_EQ(elem.numel(), 1);
    EXPECT_FLOAT_EQ(*static_cast<const float*>(elem.data()), 30.f);
}

TEST(Indexing, Index2D) {
    auto t = full({3, 4}, 0.0f);
    auto* p = static_cast<float*>(t.data());
    for (int i = 0; i < 12; ++i) p[i] = static_cast<float>(i);

    auto row = t[1];
    EXPECT_EQ(row.shape(), (std::vector<int64_t>{4}));
    const auto* rp = static_cast<const float*>(row.data());
    EXPECT_FLOAT_EQ(rp[0], 4.f);
    EXPECT_FLOAT_EQ(rp[3], 7.f);
}

TEST(Indexing, IndexNegative) {
    auto t = full({3, 4}, 0.0f);
    auto* p = static_cast<float*>(t.data());
    for (int i = 0; i < 12; ++i) p[i] = static_cast<float>(i);

    auto row = t[-1];
    const auto* rp = static_cast<const float*>(row.data());
    EXPECT_FLOAT_EQ(rp[0], 8.f);
}

TEST(Indexing, IndexOutOfRange) {
    auto t = full({3}, 1.0f);
    EXPECT_THROW(t[3],  std::out_of_range);
    EXPECT_THROW(t[-4], std::out_of_range);
}

TEST(Indexing, IndexScalarTensorThrows) {
    Tensor scalar(std::make_shared<TensorImpl>(
        std::vector<int64_t>{}, DType::Float32, Device{}));
    EXPECT_THROW(scalar[0], std::runtime_error);
}

TEST(Indexing, IndexSharesStorage) {
    auto t = full({3}, 1.0f);
    auto elem = t[0];
    *static_cast<float*>(elem.data()) = 99.f;
    EXPECT_FLOAT_EQ(*static_cast<const float*>(t.data()), 99.f);
}

// ---- slice ----

TEST(Slice, Slice1D) {
    auto t = full({6}, 0.0f);
    auto* p = static_cast<float*>(t.data());
    for (int i = 0; i < 6; ++i) p[i] = static_cast<float>(i);

    auto s = t.slice(0, 2, 5);
    EXPECT_EQ(s.shape(), (std::vector<int64_t>{3}));
    const auto* sp = static_cast<const float*>(s.data());
    EXPECT_FLOAT_EQ(sp[0], 2.f);
    EXPECT_FLOAT_EQ(sp[2], 4.f);
}

TEST(Slice, SliceColumns2D) {
    auto t = full({3, 6}, 0.0f);
    auto* p = static_cast<float*>(t.data());
    for (int i = 0; i < 18; ++i) p[i] = static_cast<float>(i);

    auto s = t.slice(1, 2, 4);
    EXPECT_EQ(s.shape(), (std::vector<int64_t>{3, 2}));
    auto row0 = s[0];
    const auto* rp = static_cast<const float*>(row0.data());
    EXPECT_FLOAT_EQ(rp[0], 2.f);
    EXPECT_FLOAT_EQ(rp[1], 3.f);
}

TEST(Slice, SliceSharesStorage) {
    auto t = full({4}, 1.0f);
    auto s = t.slice(0, 1, 3);
    *static_cast<float*>(s.data()) = 42.f;
    const auto* tp = static_cast<const float*>(t.data());
    EXPECT_FLOAT_EQ(tp[1], 42.f);
}

TEST(Slice, SliceInvalidRange) {
    auto t = full({4}, 1.0f);
    EXPECT_THROW(t.slice(0, 3, 2), std::out_of_range);
    EXPECT_THROW(t.slice(0, 0, 5), std::out_of_range);
    EXPECT_THROW(t.slice(1, 0, 1), std::out_of_range);
}

// ---- broadcasting ----

TEST(Broadcasting, ScalarBroadcast) {
    auto a = full({1}, 3.0f);
    auto b = full({4}, 2.0f);
    auto c = add(a, b);
    EXPECT_EQ(c.shape(), (std::vector<int64_t>{4}));
    const auto* p = static_cast<const float*>(c.data());
    for (int64_t i = 0; i < 4; ++i)
        EXPECT_FLOAT_EQ(p[i], 5.0f);
}

TEST(Broadcasting, BroadcastRows) {
    auto a = full({1, 4}, 1.0f);
    auto b = full({3, 4}, 2.0f);
    auto c = add(a, b);
    EXPECT_EQ(c.shape(), (std::vector<int64_t>{3, 4}));
    EXPECT_FLOAT_EQ(*static_cast<const float*>(c.data()), 3.0f);
}

TEST(Broadcasting, BroadcastBothDims) {
    auto a = full({3, 1}, 10.0f);
    auto b = full({1, 4}, 5.0f);
    auto c = mul(a, b);
    EXPECT_EQ(c.shape(), (std::vector<int64_t>{3, 4}));
    const auto* p = static_cast<const float*>(c.data());
    for (int64_t i = 0; i < 12; ++i)
        EXPECT_FLOAT_EQ(p[i], 50.0f);
}

TEST(Broadcasting, SameShapeStillWorks) {
    auto a = full({2, 3}, 2.0f);
    auto b = full({2, 3}, 3.0f);
    auto c = mul(a, b);
    EXPECT_EQ(c.shape(), (std::vector<int64_t>{2, 3}));
    EXPECT_FLOAT_EQ(*static_cast<const float*>(c.data()), 6.0f);
}

// ---- .to() ----

TEST(ToDevice, CPUToCPUIsNoop) {
    auto t = full({3}, 1.0f);
    auto t2 = t.to(Device{});
    EXPECT_FLOAT_EQ(*static_cast<const float*>(t2.data()), 1.0f);
}

TEST(ToDevice, CUDAThrows) {
    auto t = full({3}, 1.0f);
    EXPECT_THROW(t.to(Device(DeviceType::CUDA, 0)), std::runtime_error);
}
