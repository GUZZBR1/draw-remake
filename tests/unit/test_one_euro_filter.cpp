#include <gtest/gtest.h>

#include "tracking/one_euro_filter.hpp"

namespace {

using drawremake::OneEuroFilter;
using drawremake::OneEuroPointFilter;
using drawremake::Point2f;

TEST(OneEuroFilterTest, FirstSamplePassesThroughExactly) {
    OneEuroFilter filter;
    EXPECT_FLOAT_EQ(filter.filter(3.25F, 1.0 / 60.0), 3.25F);
}

TEST(OneEuroFilterTest, LowSpeedStepIsSmoothedInsteadOfTeleporting) {
    OneEuroFilter filter;
    ASSERT_FLOAT_EQ(filter.filter(0.0F, 1.0 / 60.0), 0.0F);
    const float filtered = filter.filter(1.0F, 1.0 / 60.0);
    EXPECT_GT(filtered, 0.0F);
    EXPECT_LT(filtered, 0.8F);
}

TEST(OneEuroFilterTest, HigherSignalSpeedReducesSmoothing) {
    OneEuroFilter slow;
    OneEuroFilter fast;
    ASSERT_FLOAT_EQ(slow.filter(0.0F, 1.0 / 60.0), 0.0F);
    ASSERT_FLOAT_EQ(fast.filter(0.0F, 1.0 / 60.0), 0.0F);

    constexpr double dt = 1.0 / 60.0;
    const float slow_ratio = slow.filter(0.001F, dt) / 0.001F;
    const float fast_ratio = fast.filter(1.0F, dt) / 1.0F;
    EXPECT_GT(fast_ratio, slow_ratio);
}

TEST(OneEuroPointFilterTest, FiltersCoordinatesIndependently) {
    OneEuroPointFilter filter;
    const Point2f first = filter.filter({0.0F, 2.0F}, 1.0 / 60.0);
    EXPECT_FLOAT_EQ(first.x, 0.0F);
    EXPECT_FLOAT_EQ(first.y, 2.0F);
    const Point2f second = filter.filter({1.0F, 3.0F}, 1.0 / 60.0);
    EXPECT_GT(second.x, 0.0F);
    EXPECT_LT(second.x, 1.0F);
    EXPECT_GT(second.y, 2.0F);
    EXPECT_LT(second.y, 3.0F);
}

}  // namespace
