#include <gtest/gtest.h>
#include <daedalus/core/tensor.h>
#include <daedalus/device/device.h>
#include <daedalus/ops/cpu/fill_ops.h>
#include <daedalus/ops/cpu/shape_ops.h>

static Device cpu_dev()  { return Device(DeviceType::CPU,  0); }
static Device cuda_dev() { return Device(DeviceType::CUDA, 0); }

TEST(TensorTo, CPU_Contiguous_CopiesValues) {
    Tensor t = full({2, 3}, 7.0f);
    Tensor c = t.to(cpu_dev());
    ASSERT_EQ(c.shape(), t.shape());
    const float* p = static_cast<const float*>(c.data());
    for (int64_t i = 0; i < c.numel(); ++i)
        EXPECT_FLOAT_EQ(p[i], 7.0f);
}

TEST(TensorTo, CPU_ReturnsContiguous) {
    Tensor t = full({2, 3}, 1.0f);
    Tensor c = t.to(cpu_dev());
    EXPECT_TRUE(c.is_contiguous());
}

TEST(TensorTo, CPU_IndependentCopy) {
    Tensor t = full({3}, 1.0f);
    Tensor c = t.to(cpu_dev());
    fill_(t, 99.0f);
    const float* p = static_cast<const float*>(c.data());
    EXPECT_FLOAT_EQ(p[0], 1.0f);
    EXPECT_FLOAT_EQ(p[1], 1.0f);
    EXPECT_FLOAT_EQ(p[2], 1.0f);
}

TEST(TensorTo, NonContiguous_BecomesContiguous) {
    Tensor t  = full({2, 3}, 1.0f);
    Tensor tr = transpose(t, 0, 1);
    ASSERT_FALSE(tr.is_contiguous());
    Tensor c = tr.to(cpu_dev());
    EXPECT_TRUE(c.is_contiguous());
    EXPECT_EQ(c.shape(), tr.shape());
    const float* p = static_cast<const float*>(c.data());
    for (int64_t i = 0; i < c.numel(); ++i)
        EXPECT_FLOAT_EQ(p[i], 1.0f);
}

TEST(TensorTo, PreservesShape) {
    Tensor t = zeros({4, 5, 2});
    Tensor c = t.to(cpu_dev());
    const std::vector<int64_t> expected{4, 5, 2};
    EXPECT_EQ(c.shape(), expected);
}

TEST(TensorTo, CUDA_Throws) {
    Tensor t = zeros({2, 2});
    EXPECT_THROW(t.to(cuda_dev()), std::runtime_error);
}
