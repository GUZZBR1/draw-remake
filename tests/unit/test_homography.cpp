#include <gtest/gtest.h>

#include "core/geometry.hpp"
#include "core/homography.hpp"

namespace {

using drawremake::Homography;
using drawremake::Point2f;
using drawremake::Quad;

void expectPointNear(const Point2f& actual, const Point2f& expected, double tolerance) {
    EXPECT_NEAR(actual.x, expected.x, tolerance);
    EXPECT_NEAR(actual.y, expected.y, tolerance);
}

TEST(HomographyTest, MapsSourceCornersToNormalizedDestination) {
    const Quad source{{{100.0F, 50.0F}, {500.0F, 60.0F}, {490.0F, 400.0F}, {90.0F, 390.0F}}};
    const Quad destination{{{0.0F, 0.0F}, {1.0F, 0.0F}, {1.0F, 1.0F}, {0.0F, 1.0F}}};

    const auto homography = Homography::fromPointCorrespondences(source, destination);
    ASSERT_TRUE(homography.has_value());

    for (std::size_t i = 0; i < source.size(); ++i) {
        expectPointNear(homography->apply(source[i]), destination[i], 1e-5);
    }
}

TEST(HomographyTest, InverseRoundTripsImageAndPaperPoints) {
    const Quad source{{{100.0F, 50.0F}, {500.0F, 60.0F}, {490.0F, 400.0F}, {90.0F, 390.0F}}};
    const Quad destination{{{0.0F, 0.0F}, {1.0F, 0.0F}, {1.0F, 1.0F}, {0.0F, 1.0F}}};

    const auto homography = Homography::fromPointCorrespondences(source, destination);
    ASSERT_TRUE(homography.has_value());
    const auto inverse = homography->inverted();
    ASSERT_TRUE(inverse.has_value());

    const Point2f imagePoint{250.0F, 180.0F};
    const Point2f paperPoint = homography->apply(imagePoint);
    expectPointNear(inverse->apply(paperPoint), imagePoint, 1e-3);
}

TEST(HomographyTest, RejectsDegenerateCorrespondences) {
    const Quad source{{{10.0F, 10.0F}, {10.0F, 10.0F}, {20.0F, 20.0F}, {30.0F, 10.0F}}};
    const Quad destination{{{0.0F, 0.0F}, {1.0F, 0.0F}, {1.0F, 1.0F}, {0.0F, 1.0F}}};

    EXPECT_FALSE(Homography::fromPointCorrespondences(source, destination).has_value());
}

}  // namespace
