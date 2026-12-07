#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "tracking/gradient_pen_tracker.hpp"

namespace {

using namespace drawremake;

// Textured paper with a dark thick diagonal "pen" whose tip sits at `tip`.
FramePacket penFrame(std::uint64_t sequence, float tip_x, float tip_y, bool with_pen = true) {
    cv::Mat image(480, 640, CV_8UC1);
    cv::randu(image, 150, 170);
    cv::GaussianBlur(image, image, cv::Size(5, 5), 0.0);
    for (int i = 0; i < 12; ++i) {  // static texture so LK has something to ignore
        cv::circle(image, cv::Point(40 + i * 50, 40), 6, 90, -1);
    }
    if (with_pen) {
        cv::line(image, cv::Point2f(tip_x, tip_y), cv::Point2f(tip_x + 70.0F, tip_y - 40.0F), 30, 7, cv::LINE_AA);
    }
    std::vector<std::byte> pixels(image.total());
    std::memcpy(pixels.data(), image.data, pixels.size());
    return FramePacket::fromVector(sequence, static_cast<std::int64_t>(sequence), 640, 480, PixelFormat::Gray8,
                                   std::move(pixels));
}

PaperState paper() {
    PaperState state;
    state.corners_image = {{{0, 0}, {640, 0}, {640, 480}, {0, 480}}};
    state.image_to_normalized = Homography::fromPointCorrespondences(
        state.corners_image, Quad{{{0, 0}, {1, 0}, {1, 1}, {0, 1}}});
    return state;
}

TEST(GradientPenTrackerTest, StaysLostUntilSeedFrame) {
    GradientPenTracker tracker({.seed_sequence = 5, .seed_tip_image = {300, 250}});
    EXPECT_EQ(tracker.update(penFrame(0, 300, 250), paper()).status, PenTrackingState::Lost);
}

TEST(GradientPenTrackerTest, FollowsTranslatingPenWithSubTwoPixelError) {
    GradientPenTracker tracker({.seed_sequence = 0, .seed_tip_image = {300, 250}});
    float x = 300.0F;
    float y = 250.0F;
    for (std::uint64_t s = 0; s < 20; ++s, x += 2.5F, y += 1.0F) {
        const auto obs = tracker.update(penFrame(s, x, y), paper());
        ASSERT_TRUE(obs.tip_visible) << "frame " << s;
        EXPECT_LT(std::hypot(obs.tip_image->x - x, obs.tip_image->y - y), 2.0F) << "frame " << s;
    }
}

TEST(GradientPenTrackerTest, ReportsLostWithoutExtrapolatingWhenPenDisappears) {
    GradientPenTracker tracker({.seed_sequence = 0, .seed_tip_image = {300, 250}});
    ASSERT_TRUE(tracker.update(penFrame(0, 300, 250), paper()).tip_visible);
    const auto obs = tracker.update(penFrame(1, 300, 250, false), paper());
    EXPECT_FALSE(obs.tip_visible);
    EXPECT_EQ(obs.status, PenTrackingState::Lost);
    EXPECT_FALSE(obs.tip_image.has_value());
    EXPECT_FALSE(tracker.update(penFrame(2, 300, 250), paper()).tip_visible);  // no silent reacquisition
}

}  // namespace
