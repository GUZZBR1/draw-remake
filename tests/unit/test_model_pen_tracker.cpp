#include <gtest/gtest.h>

#include <deque>
#include <vector>

#include "tracking/model_pen_tracker.hpp"

namespace {

using namespace drawremake;

class ScriptedModel : public TipModel {
public:
    std::deque<TipPeak> peaks;
    std::vector<TipRegion> regions;
    int resets = 0;

    void reset() override { ++resets; }

    std::optional<TipPeak> locate(const FramePacket&, const TipRegion& region) override {
        regions.push_back(region);
        if (peaks.empty()) {
            return std::nullopt;
        }
        const TipPeak peak = peaks.front();
        peaks.pop_front();
        return peak;
    }
};

FramePacket frameAt(std::uint64_t sequence) {
    return FramePacket::fromVector(sequence, static_cast<std::int64_t>(sequence), 640, 480, PixelFormat::Bgr8,
                                   std::vector<std::byte>(640 * 480 * 3));
}

PaperState paper() {
    PaperState state;
    state.corners_image = {{{100, 100}, {500, 100}, {500, 400}, {100, 400}}};
    state.image_to_normalized = Homography::fromPointCorrespondences(
        state.corners_image, Quad{{{0, 0}, {1, 0}, {1, 1}, {0, 1}}});
    return state;
}

TEST(ModelPenTrackerTest, ClaimsTrackingOnlyAfterTwoConsistentDetections) {
    ScriptedModel model;
    model.peaks = {{{300, 250}, 0.9F}, {{310, 252}, 0.9F}};
    ModelPenTracker tracker(model);
    EXPECT_EQ(tracker.update(frameAt(0), paper()).status, PenTrackingState::Acquiring);
    const auto second = tracker.update(frameAt(1), paper());
    EXPECT_EQ(second.status, PenTrackingState::Tracking);
    EXPECT_TRUE(second.tip_visible);
    EXPECT_EQ(model.regions.back().width, 256);
}

TEST(ModelPenTrackerTest, DeclaresLostWithoutPositionWhenEvidenceIsWeak) {
    ScriptedModel model;
    model.peaks = {{{300, 250}, 0.9F}, {{300, 250}, 0.1F}, {{300, 250}, 0.2F}};
    ModelPenTracker tracker(model);
    (void)tracker.update(frameAt(0), paper());
    const auto lost = tracker.update(frameAt(1), paper());
    EXPECT_EQ(lost.status, PenTrackingState::Lost);
    EXPECT_FALSE(lost.tip_visible);
    EXPECT_FALSE(lost.tip_image.has_value());
    EXPECT_FALSE(lost.tip_normalized.has_value());
    EXPECT_EQ(model.regions.size(), 3U);  // roi miss falls back to the whole sheet
}

TEST(ModelPenTrackerTest, LargeJumpRestartsAcquisition) {
    ScriptedModel model;
    model.peaks = {{{150, 150}, 0.9F}, {{450, 350}, 0.9F}};
    ModelPenTracker tracker(model);
    (void)tracker.update(frameAt(0), paper());
    EXPECT_EQ(tracker.update(frameAt(1), paper()).status, PenTrackingState::Acquiring);
}

TEST(ModelPenTrackerTest, NoPaperMeansNoInference) {
    ScriptedModel model;
    ModelPenTracker tracker(model);
    EXPECT_EQ(tracker.update(frameAt(0), PaperState{}).status, PenTrackingState::Lost);
    EXPECT_TRUE(model.regions.empty());
}

TEST(ModelPenTrackerTest, TwoStageUsesNative128RoiModelAndFallsBackToGlobal) {
    ScriptedModel global_model;
    ScriptedModel roi_model;
    global_model.peaks = {{{300, 250}, 0.9F}, {{315, 255}, 0.85F}};
    roi_model.peaks = {{{305, 252}, 0.92F}, {{305, 252}, 0.10F}};
    ModelPenTracker tracker(global_model, ModelPenTrackerConfig{}, &roi_model);

    // Frame 0: global acquisition
    EXPECT_EQ(tracker.update(frameAt(0), paper()).status, PenTrackingState::Acquiring);
    EXPECT_EQ(global_model.regions.size(), 1U);
    EXPECT_TRUE(roi_model.regions.empty());

    // Frame 1: native 128x128 ROI model tracks without calling global model
    const auto tracked = tracker.update(frameAt(1), paper());
    EXPECT_EQ(tracked.status, PenTrackingState::Tracking);
    EXPECT_EQ(roi_model.regions.size(), 1U);
    EXPECT_EQ(roi_model.regions[0].width, 128);
    EXPECT_EQ(roi_model.regions[0].height, 128);
    EXPECT_EQ(global_model.regions.size(), 1U);

    // Frame 2: ROI miss falls back to global model
    const auto recovered = tracker.update(frameAt(2), paper());
    EXPECT_EQ(recovered.status, PenTrackingState::Tracking);
    EXPECT_EQ(roi_model.regions.size(), 2U);
    EXPECT_EQ(global_model.regions.size(), 2U);
}

}  // namespace

TEST(ModelPenTrackerTest, LossResetsTemporalHistoryOfRoiModel) {
    ScriptedModel global_model;
    ScriptedModel roi_model;
    global_model.peaks = {{{300, 250}, 0.9F}};
    roi_model.peaks = {{{305, 252}, 0.10F}};
    ModelPenTracker tracker(global_model, ModelPenTrackerConfig{}, &roi_model);

    (void)tracker.update(frameAt(0), paper());
    EXPECT_EQ(roi_model.resets, 0);
    // ROI misses and the global model has nothing: tracker is lost, ROI history must be dropped.
    EXPECT_FALSE(tracker.update(frameAt(1), paper()).tip_visible);
    EXPECT_EQ(roi_model.resets, 1);
}
