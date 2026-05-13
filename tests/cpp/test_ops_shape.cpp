#include <gtest/gtest.h>
#include <daedalus/ops/cpu/fill_ops.h>
#include <daedalus/ops/cpu/shape_ops.h>

TEST(ShapeOps, ReshapeMetadata) {
    auto t = zeros({2, 3});
    auto r = reshape(t, {3, 2});
    EXPECT_EQ(r.shape(),   (std::vector<int64_t>{3, 2}));
    EXPECT_EQ(r.strides(), (std::vector<int64_t>{2, 1}));
    EXPECT_EQ(r.numel(), 6);
}

TEST(ShapeOps, ReshapeSharesStorage) {
    auto t = full({6}, 7.0f);
    auto r = reshape(t, {2, 3});
    EXPECT_EQ(r.data(), t.data());
}

TEST(ShapeOps, ReshapeToFlat) {
    auto t = zeros({2, 3});
    auto r = reshape(t, {6});
    EXPECT_EQ(r.shape(),   (std::vector<int64_t>{6}));
    EXPECT_EQ(r.strides(), (std::vector<int64_t>{1}));
}

TEST(ShapeOps, ReshapeNumelMismatch) {
    auto t = zeros({2, 3});
    EXPECT_THROW(reshape(t, {2, 4}), std::invalid_argument);
}

TEST(ShapeOps, ReshapeNonContiguousThrows) {
    auto t  = zeros({2, 3});
    auto tr = transpose(t, 0, 1);   // non-contiguous view
    EXPECT_THROW(reshape(tr, {6}), std::runtime_error);
}

TEST(ShapeOps, TransposeMetadata) {
    auto t = zeros({2, 3});
    auto r = transpose(t, 0, 1);
    EXPECT_EQ(r.shape(),   (std::vector<int64_t>{3, 2}));
    EXPECT_EQ(r.strides(), (std::vector<int64_t>{1, 3}));
}

TEST(ShapeOps, TransposeSharesStorage) {
    auto t = zeros({2, 3});
    auto r = transpose(t, 0, 1);
    EXPECT_EQ(r.data(), t.data());
}

TEST(ShapeOps, TransposeIsNotContiguous) {
    auto t = zeros({2, 3});
    EXPECT_FALSE(transpose(t, 0, 1).is_contiguous());
}

TEST(ShapeOps, TransposeInvalidDim) {
    auto t = zeros({2, 3});
    EXPECT_THROW(transpose(t,  0, 3), std::out_of_range);
    EXPECT_THROW(transpose(t, -1, 0), std::out_of_range);
}

TEST(ShapeOps, TransposeSameDimIsNoop) {
    auto t = zeros({2, 3});
    auto r = transpose(t, 1, 1);
    EXPECT_EQ(r.shape(),   t.shape());
    EXPECT_EQ(r.strides(), t.strides());
}
