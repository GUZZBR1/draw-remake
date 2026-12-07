#include <gtest/gtest.h>

#include <cstring>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "ink/ink_persistence_verifier.hpp"

namespace {

using namespace drawremake;

enum class Scene { Ink, HoverOnly, HandShadow };

PaperState paper() {
    PaperState state;
    state.corners_image = {{{0, 0}, {640, 0}, {640, 480}, {0, 480}}};
    state.image_to_normalized = Homography::fromPointCorrespondences(
        state.corners_image, Quad{{{0, 0}, {1, 0}, {1, 1}, {0, 1}}});
    return state;
}

// Textured page; `ink_until_x` of a horizontal stroke is already written; optional resting-hand shadow.
FramePacket page(std::uint64_t sequence, float ink_until_x, bool shadow) {
    cv::Mat image(480, 640, CV_8UC1, cv::Scalar(200));
    cv::RNG rng(7);  // same texture every frame: the paper does not change
    cv::Mat noise(480, 640, CV_8UC1);
    rng.fill(noise, cv::RNG::UNIFORM, 0, 6);
    image += noise;
    if (ink_until_x > 200.0F) {
        cv::line(image, cv::Point(200, 240), cv::Point(static_cast<int>(ink_until_x), 240), 40, 2, cv::LINE_AA);
    }
    if (shadow) {
        cv::Mat blob(480, 640, CV_32F, cv::Scalar(0));
        cv::circle(blob, cv::Point(300, 260), 90, 1.0, -1);
        cv::GaussianBlur(blob, blob, cv::Size(0, 0), 35.0);
        cv::Mat f;
        image.convertTo(f, CV_32F);
        f -= 70.0F * blob;
        f.convertTo(image, CV_8U);
    }
    std::vector<std::byte> pixels(image.total());
    std::memcpy(pixels.data(), image.data, pixels.size());
    return FramePacket::fromVector(sequence, static_cast<std::int64_t>(sequence), 640, 480, PixelFormat::Gray8,
                                   std::move(pixels));
}

PenObservation tipAt(std::uint64_t sequence, float x, float y) {
    PenObservation pen;
    pen.sequence = sequence;
    pen.status = PenTrackingState::Tracking;
    pen.tip_visible = true;
    pen.tip_normalized = Point2f{x / 640.0F, y / 480.0F};
    return pen;
}

// 20 idle frames, 40 frames of pen travelling right at 5 px/frame, then 120 frames with the pen gone.
std::vector<InkPersistenceResult> run(Scene scene) {
    InkPersistenceVerifier verifier;
    std::vector<InkPersistenceResult> all;
    const PaperState state = paper();
    PenObservation absent;
    for (std::uint64_t s = 0; s < 180; ++s) {
        const bool writing = s >= 20 && s < 60;
        const float x = 200.0F + 5.0F * static_cast<float>(s - 20);
        const float ink = scene == Scene::Ink ? (s < 20 ? 0.0F : std::min(x, 395.0F)) : 0.0F;
        const bool shadow = scene == Scene::HandShadow && s >= 20;
        const PenObservation pen = tipAt(s, x, 240.0F);
        for (const auto& r : verifier.update(page(s, ink, shadow), state, writing ? &pen : &absent)) {
            all.push_back(r);
        }
    }
    return all;
}

bool anyConfirmed(const std::vector<InkPersistenceResult>& results) {
    for (const auto& r : results) {
        if (r.confirmed) {
            return true;
        }
    }
    return false;
}

TEST(InkPersistenceVerifierTest, ConfirmsInkLeftAlongTheTrajectoryAfterThePenLeaves) {
    const auto results = run(Scene::Ink);
    ASSERT_FALSE(results.empty());
    EXPECT_TRUE(anyConfirmed(results));
}

TEST(InkPersistenceVerifierTest, DoesNotConfirmWhenThePenOnlyHovered) {
    const auto results = run(Scene::HoverOnly);
    ASSERT_FALSE(results.empty());
    EXPECT_FALSE(anyConfirmed(results));
}

TEST(InkPersistenceVerifierTest, SmoothHandShadowIsNotInk) {
    const auto results = run(Scene::HandShadow);
    ASSERT_FALSE(results.empty());
    EXPECT_FALSE(anyConfirmed(results));
}

TEST(InkPersistenceVerifierTest, NeverJudgesWhileThePenIsStillOnTheRegion) {
    InkPersistenceVerifier verifier;
    const PaperState state = paper();
    for (std::uint64_t s = 0; s < 120; ++s) {
        const PenObservation pen = tipAt(s, 300.0F + static_cast<float>(s % 7), 240.0F);
        EXPECT_TRUE(verifier.update(page(s, 0.0F, false), state, &pen).empty()) << "frame " << s;
    }
}

}  // namespace
