#include <gtest/gtest.h>

#include <cstdint>

#include "capture/synthetic_frame_source.hpp"
#include "paper/paper_tracker.hpp"
#include "tracking/pen_detector.hpp"
#include "tracking/pen_tracker.hpp"

namespace {

using drawremake::PaperTracker;
using drawremake::PenTracker;
using drawremake::PenTrackerConfig;
using drawremake::PenTrackingState;
using drawremake::Point2f;
using drawremake::SyntheticFrameSource;
using drawremake::SyntheticSceneSpec;

Point2f expectedPenPosition(const SyntheticSceneSpec& spec, std::uint64_t sequence) {
    const float denominator = static_cast<float>(spec.frame_count > 1 ? spec.frame_count - 1 : 1);
    const float t = static_cast<float>(sequence) / denominator;
    return {spec.pen_start_normalized.x + t * (spec.pen_end_normalized.x - spec.pen_start_normalized.x),
            spec.pen_start_normalized.y + t * (spec.pen_end_normalized.y - spec.pen_start_normalized.y)};
}

TEST(PenTrackerTest, AssistedAcquisitionProducesVisibleTipInPaperCoordinates) {
    SyntheticSceneSpec spec;
    spec.frame_count = 2;
    spec.pen_enabled = true;
    SyntheticFrameSource source(spec);
    const auto frame = source.next();
    ASSERT_TRUE(frame.has_value());

    PaperTracker paper_tracker;
    const auto paper = paper_tracker.update(*frame);

    PenTrackerConfig config;
    config.assisted_tip_normalized = spec.pen_start_normalized;
    PenTracker tracker(config);
    const auto observation = tracker.update(*frame, paper);

    EXPECT_EQ(observation.status, PenTrackingState::Tracking);
    EXPECT_TRUE(observation.tip_visible);
    ASSERT_TRUE(observation.tip_image.has_value());
    ASSERT_TRUE(observation.tip_normalized.has_value());
    EXPECT_NEAR(observation.tip_normalized->x, spec.pen_start_normalized.x, 0.03F);
    EXPECT_NEAR(observation.tip_normalized->y, spec.pen_start_normalized.y, 0.03F);
    EXPECT_GT(observation.confidence, 0.4F);
}

TEST(PenTrackerTest, TracksMovingSyntheticPenWithSmallNormalizedError) {
    SyntheticSceneSpec spec;
    spec.frame_count = 12;
    spec.pen_enabled = true;
    spec.pen_start_normalized = {0.30F, 0.32F};
    spec.pen_end_normalized = {0.62F, 0.57F};
    SyntheticFrameSource source(spec);

    PaperTracker paper_tracker;
    PenTrackerConfig config;
    config.assisted_tip_normalized = spec.pen_start_normalized;
    PenTracker tracker(config);
    drawremake::PenObservation last;

    while (const auto frame = source.next()) {
        const auto paper = paper_tracker.update(*frame);
        last = tracker.update(*frame, paper);
    }

    const Point2f expected = expectedPenPosition(spec, static_cast<std::uint64_t>(spec.frame_count - 1));
    EXPECT_EQ(last.status, PenTrackingState::Tracking);
    EXPECT_TRUE(last.tip_visible);
    ASSERT_TRUE(last.tip_normalized.has_value());
    EXPECT_NEAR(last.tip_normalized->x, expected.x, 0.035F);
    EXPECT_NEAR(last.tip_normalized->y, expected.y, 0.035F);
}

TEST(PenTrackerTest, EstimatesPenAxisDirection) {
    SyntheticSceneSpec spec;
    spec.frame_count = 6;
    spec.pen_enabled = true;
    SyntheticFrameSource source(spec);
    PaperTracker paper_tracker;
    PenTracker tracker;
    drawremake::PenObservation last;
    while (const auto frame = source.next()) {
        const auto paper = paper_tracker.update(*frame);
        last = tracker.update(*frame, paper);
    }

    ASSERT_TRUE(last.axis_image.has_value());
    const float dot = last.axis_image->x * 0.5580F + last.axis_image->y * -0.8299F;
    EXPECT_GT(dot, 0.97F);
    EXPECT_GT(last.axis_confidence, 0.4F);
}

TEST(SimplePenDetectorTest, DetectsSyntheticPenTipWithoutAssistance) {
    SyntheticSceneSpec spec;
    spec.frame_count = 2;
    spec.pen_enabled = true;
    SyntheticFrameSource source(spec);
    const auto frame = source.next();
    ASSERT_TRUE(frame.has_value());

    PaperTracker paper_tracker;
    const auto paper = paper_tracker.update(*frame);
    drawremake::SimplePenDetector detector;
    const auto detection = detector.detect(*frame, paper);

    ASSERT_TRUE(detection.has_value());
    const auto normalized_to_image = paper.image_to_normalized->inverted();
    ASSERT_TRUE(normalized_to_image.has_value());
    const auto expected_tip = normalized_to_image->apply(spec.pen_start_normalized);
    EXPECT_NEAR(detection->tip_image.x, expected_tip.x, 5.0F);
    EXPECT_NEAR(detection->tip_image.y, expected_tip.y, 5.0F);
    EXPECT_GT(detection->confidence, 0.55F);
    EXPECT_GT(detection->length_px, 45.0F);
}

TEST(SimplePenDetectorTest, DoesNotDetectBlankPaper) {
    SyntheticSceneSpec spec;
    spec.frame_count = 2;
    spec.pen_enabled = false;
    SyntheticFrameSource source(spec);
    const auto frame = source.next();
    ASSERT_TRUE(frame.has_value());

    PaperTracker paper_tracker;
    const auto paper = paper_tracker.update(*frame);
    drawremake::SimplePenDetector detector;
    EXPECT_FALSE(detector.detect(*frame, paper).has_value());
}

TEST(PenTrackerTest, AutomaticallyAcquiresAndTracksMovingSyntheticPen) {
    SyntheticSceneSpec spec;
    spec.frame_count = 12;
    spec.pen_enabled = true;
    spec.pen_start_normalized = {0.30F, 0.32F};
    spec.pen_end_normalized = {0.62F, 0.57F};
    SyntheticFrameSource source(spec);

    PaperTracker paper_tracker;
    PenTrackerConfig config;
    config.assisted_tip_normalized.reset();
    config.automatic_acquisition = true;
    PenTracker tracker(config);
    drawremake::PenObservation first;
    drawremake::PenObservation last;
    bool first_update = true;

    while (const auto frame = source.next()) {
        const auto paper = paper_tracker.update(*frame);
        const auto observation = tracker.update(*frame, paper);
        if (first_update) {
            first = observation;
            first_update = false;
        }
        last = observation;
    }

    const Point2f expected = expectedPenPosition(spec, static_cast<std::uint64_t>(spec.frame_count - 1));
    EXPECT_EQ(first.status, PenTrackingState::Acquiring);
    EXPECT_TRUE(first.tip_visible);
    EXPECT_EQ(last.status, PenTrackingState::Tracking);
    EXPECT_TRUE(last.tip_visible);
    ASSERT_TRUE(last.tip_normalized.has_value());
    EXPECT_NEAR(last.tip_normalized->x, expected.x, 0.045F);
    EXPECT_NEAR(last.tip_normalized->y, expected.y, 0.045F);
}

TEST(PenTrackerTest, RemainsLostWhenAutomaticAcquisitionFindsNoPen) {
    SyntheticSceneSpec spec;
    spec.frame_count = 2;
    spec.pen_enabled = false;
    SyntheticFrameSource source(spec);
    const auto frame = source.next();
    ASSERT_TRUE(frame.has_value());

    PaperTracker paper_tracker;
    const auto paper = paper_tracker.update(*frame);
    PenTrackerConfig config;
    config.assisted_tip_normalized.reset();
    config.automatic_acquisition = true;
    PenTracker tracker(config);
    const auto observation = tracker.update(*frame, paper);

    EXPECT_EQ(observation.status, PenTrackingState::Lost);
    EXPECT_FALSE(observation.tip_visible);
}

TEST(PenTrackerTest, KeepsTrackingThroughFastInitialMotion) {
    SyntheticSceneSpec spec;
    spec.frame_count = 4;
    spec.pen_enabled = true;
    SyntheticFrameSource source(spec);
    PaperTracker paper_tracker;
    PenTracker tracker;

    int visible_tracking_frames = 0;
    while (const auto frame = source.next()) {
        const auto paper = paper_tracker.update(*frame);
        const auto observation = tracker.update(*frame, paper);
        if (observation.tip_visible &&
            (observation.status == PenTrackingState::Tracking || observation.status == PenTrackingState::Acquiring)) {
            ++visible_tracking_frames;
        }
    }
    EXPECT_EQ(visible_tracking_frames, spec.frame_count);
}

TEST(PenTrackerTest, ReacquiresAfterTemporaryOcclusion) {
    SyntheticSceneSpec spec;
    spec.frame_count = 12;
    spec.pen_enabled = true;
    spec.pen_hidden_start_frame = 4;
    spec.pen_hidden_end_frame = 8;
    SyntheticFrameSource source(spec);

    PaperTracker paper_tracker;
    PenTracker tracker;
    bool saw_invisible_coast = false;
    int first_tracking_after_occlusion = -1;
    while (const auto frame = source.next()) {
        const auto paper = paper_tracker.update(*frame);
        const auto observation = tracker.update(*frame, paper);
        if (frame->sequence >= 4 && frame->sequence < 8 &&
            observation.status == PenTrackingState::Coasting && !observation.tip_visible) {
            saw_invisible_coast = true;
        }
        if (frame->sequence >= 8 && first_tracking_after_occlusion < 0 &&
            (observation.status == PenTrackingState::Tracking || observation.status == PenTrackingState::Acquiring) &&
            observation.tip_visible) {
            first_tracking_after_occlusion = static_cast<int>(frame->sequence);
        }
    }

    EXPECT_TRUE(saw_invisible_coast);
    EXPECT_GE(first_tracking_after_occlusion, 8);
    EXPECT_LE(first_tracking_after_occlusion, 10);
}

TEST(PenTrackerTest, CoastsWithoutVisibilityThenBecomesLost) {
    SyntheticSceneSpec spec;
    spec.frame_count = 2;
    spec.pen_enabled = true;
    SyntheticFrameSource pen_source(spec);
    const auto initial = pen_source.next();
    ASSERT_TRUE(initial.has_value());

    PaperTracker paper_tracker;
    const auto initial_paper = paper_tracker.update(*initial);
    PenTrackerConfig config;
    config.assisted_tip_normalized = spec.pen_start_normalized;
    config.max_coast_frames = 3;
    PenTracker tracker(config);
    ASSERT_EQ(tracker.update(*initial, initial_paper).status, PenTrackingState::Tracking);

    SyntheticSceneSpec blank_spec = spec;
    blank_spec.pen_enabled = false;
    blank_spec.frame_count = 5;
    SyntheticFrameSource blank_source(blank_spec);

    bool saw_coasting_without_visibility = false;
    drawremake::PenObservation last;
    while (const auto frame = blank_source.next()) {
        const auto paper = paper_tracker.update(*frame);
        last = tracker.update(*frame, paper);
        if (last.status == PenTrackingState::Coasting) {
            saw_coasting_without_visibility = saw_coasting_without_visibility || !last.tip_visible;
        }
    }

    EXPECT_TRUE(saw_coasting_without_visibility);
    EXPECT_EQ(last.status, PenTrackingState::Lost);
    EXPECT_FALSE(last.tip_visible);
    EXPECT_FALSE(last.tip_image.has_value());
}

}  // namespace
