#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

#include "capture/synthetic_frame_source.hpp"
#include "core/frame.hpp"
#include "paper/paper_tracker.hpp"

namespace {

using drawremake::FramePacket;
using drawremake::PaperState;
using drawremake::PaperStatus;
using drawremake::PaperTracker;
using drawremake::PaperTrackerConfig;
using drawremake::PixelFormat;
using drawremake::Point2f;
using drawremake::Quad;
using drawremake::SyntheticFrameSource;
using drawremake::SyntheticSceneSpec;

Quad expectedCornersInPixels(const SyntheticSceneSpec& spec) {
    Quad corners{};
    for (std::size_t i = 0; i < corners.size(); ++i) {
        corners[i].x = spec.paper_corners_normalized[i].x * static_cast<float>(spec.width - 1);
        corners[i].y = spec.paper_corners_normalized[i].y * static_cast<float>(spec.height - 1);
    }
    return corners;
}

void expectCornersNear(const Quad& actual, const Quad& expected, float tolerance) {
    for (std::size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i].x, expected[i].x, tolerance) << "corner " << i << " x";
        EXPECT_NEAR(actual[i].y, expected[i].y, tolerance) << "corner " << i << " y";
    }
}

Point2f lineIntersection(const Point2f& a1, const Point2f& a2, const Point2f& b1, const Point2f& b2) {
    const float a_dx = a2.x - a1.x;
    const float a_dy = a2.y - a1.y;
    const float b_dx = b2.x - b1.x;
    const float b_dy = b2.y - b1.y;
    const float denominator = a_dx * b_dy - a_dy * b_dx;
    const float t = ((b1.x - a1.x) * b_dy - (b1.y - a1.y) * b_dx) / denominator;
    return {a1.x + t * a_dx, a1.y + t * a_dy};
}

FramePacket makeUniformDarkFrame(std::uint64_t sequence, int width = 640, int height = 480) {
    const int stride = width * 3;
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height), std::byte{52});
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 16'666'666, width,
                                   height, PixelFormat::Bgr8, std::move(pixels), stride);
}

TEST(PaperTrackerTest, DetectsSyntheticPaperCornersAndComputesHomography) {
    SyntheticSceneSpec spec;
    spec.frame_count = 1;
    SyntheticFrameSource source(spec);
    const auto frame = source.next();
    ASSERT_TRUE(frame.has_value());

    PaperTracker tracker;
    const PaperState state = tracker.update(*frame);

    EXPECT_NE(state.status, PaperStatus::Lost);
    ASSERT_TRUE(state.image_to_normalized.has_value());
    EXPECT_GT(state.confidence, 0.5F);
    expectCornersNear(state.corners_image, expectedCornersInPixels(spec), 6.0F);
}

TEST(PaperTrackerTest, LocksAfterConsecutiveDetectionsAndMapsCenterToNormalizedCenter) {
    SyntheticSceneSpec spec;
    spec.frame_count = 3;
    SyntheticFrameSource source(spec);
    PaperTracker tracker;

    PaperState state;
    for (int i = 0; i < 3; ++i) {
        const auto frame = source.next();
        ASSERT_TRUE(frame.has_value());
        state = tracker.update(*frame);
    }

    EXPECT_EQ(state.status, PaperStatus::Locked);
    ASSERT_TRUE(state.image_to_normalized.has_value());

    const Quad corners = expectedCornersInPixels(spec);
    const Point2f projective_center = lineIntersection(corners[0], corners[2], corners[1], corners[3]);
    const Point2f normalized_center = state.image_to_normalized->apply(projective_center);
    EXPECT_NEAR(normalized_center.x, 0.5F, 0.02F);
    EXPECT_NEAR(normalized_center.y, 0.5F, 0.02F);
}

TEST(PaperTrackerTest, DegradesBrieflyThenLosesPaperWhenDetectionDisappears) {
    SyntheticSceneSpec spec;
    spec.frame_count = 3;
    SyntheticFrameSource source(spec);
    PaperTracker tracker;

    PaperState state;
    for (int i = 0; i < 3; ++i) {
        const auto frame = source.next();
        ASSERT_TRUE(frame.has_value());
        state = tracker.update(*frame);
    }
    ASSERT_EQ(state.status, PaperStatus::Locked);

    state = tracker.update(makeUniformDarkFrame(3));
    EXPECT_EQ(state.status, PaperStatus::Degraded);
    EXPECT_TRUE(state.image_to_normalized.has_value());

    for (std::uint64_t sequence = 4; sequence < 20; ++sequence) {
        state = tracker.update(makeUniformDarkFrame(sequence));
    }
    EXPECT_EQ(state.status, PaperStatus::Lost);
    EXPECT_FALSE(state.image_to_normalized.has_value());
}

TEST(PaperTrackerTest, FixedCornersOverrideDetection) {
    SyntheticSceneSpec spec;
    spec.frame_count = 2;
    SyntheticFrameSource source(spec);
    const auto frame = source.next();
    ASSERT_TRUE(frame.has_value());

    PaperTrackerConfig config;
    config.fixed_corners_normalized = Quad{{{0.2F, 0.2F}, {0.8F, 0.2F}, {0.8F, 0.8F}, {0.2F, 0.8F}}};
    PaperTracker tracker(config);
    const auto state = tracker.update(*frame);

    EXPECT_EQ(state.status, PaperStatus::Locked);
    EXPECT_NEAR(state.confidence, 1.0F, 1.0e-5F);
    ASSERT_TRUE(state.image_to_normalized.has_value());
    const auto center = state.image_to_normalized->apply({0.5F * (frame->width - 1), 0.5F * (frame->height - 1)});
    EXPECT_NEAR(center.x, 0.5F, 0.02F);
    EXPECT_NEAR(center.y, 0.5F, 0.02F);
}

}  // namespace
