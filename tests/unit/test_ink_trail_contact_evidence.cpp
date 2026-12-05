#include <gtest/gtest.h>

#include "capture/synthetic_frame_source.hpp"
#include "contact/ink_trail_contact_evidence.hpp"
#include "paper/paper_tracker.hpp"
#include "tracking/pen_tracker.hpp"

namespace {

using drawremake::InkTrailContactEvidenceExtractor;
using drawremake::PaperTracker;
using drawremake::PenTracker;
using drawremake::PenTrackerConfig;
using drawremake::SyntheticFrameSource;
using drawremake::SyntheticSceneSpec;

struct ReplayResult {
    float last_score = 0.0F;
    float last_confidence = 0.0F;
    bool visible = false;
};

ReplayResult replayEvidence(bool ink_enabled, bool preexisting_mark = false) {
    SyntheticSceneSpec spec;
    spec.frame_count = 8;
    spec.pen_enabled = true;
    spec.pen_contact_enabled = true;
    spec.ink_enabled = ink_enabled;
    spec.preexisting_mark_enabled = preexisting_mark;
    SyntheticFrameSource source(spec);
    PaperTracker paper_tracker;
    PenTrackerConfig pen_config;
    pen_config.assisted_tip_normalized = spec.pen_start_normalized;
    PenTracker pen_tracker(pen_config);
    InkTrailContactEvidenceExtractor extractor;

    ReplayResult result;
    while (const auto frame = source.next()) {
        const auto paper = paper_tracker.update(*frame);
        const auto pen = pen_tracker.update(*frame, paper);
        const auto evidence = extractor.extract(*frame, pen);
        result.last_score = evidence.new_ink_score;
        result.last_confidence = evidence.evidence_confidence;
        result.visible = evidence.pen_visible;
    }
    return result;
}

TEST(InkTrailContactEvidenceTest, DetectsDepositedInkBehindMovingPen) {
    const auto result = replayEvidence(true);
    EXPECT_TRUE(result.visible);
    EXPECT_GT(result.last_score, 0.45F);
    EXPECT_GT(result.last_confidence, 0.25F);
}

TEST(InkTrailContactEvidenceTest, DoesNotInventInkWhenContactIsAbsent) {
    const auto result = replayEvidence(false);
    EXPECT_TRUE(result.visible);
    EXPECT_LT(result.last_score, 0.35F);
}

TEST(InkTrailContactEvidenceTest, PenShaftDoesNotCountAsInkWhenMovingTowardTail) {
    SyntheticSceneSpec spec;
    spec.frame_count = 8;
    spec.pen_enabled = true;
    spec.pen_contact_enabled = true;
    spec.ink_enabled = false;
    spec.pen_start_normalized = {0.56F, 0.34F};
    spec.pen_end_normalized = {0.34F, 0.56F};
    SyntheticFrameSource source(spec);
    PaperTracker paper_tracker;
    PenTracker pen_tracker;
    InkTrailContactEvidenceExtractor extractor;

    float last_score = 0.0F;
    while (const auto frame = source.next()) {
        const auto paper = paper_tracker.update(*frame);
        const auto pen = pen_tracker.update(*frame, paper);
        const auto evidence = extractor.extract(*frame, pen);
        last_score = evidence.new_ink_score;
    }
    EXPECT_LT(last_score, 0.35F);
}

TEST(InkTrailContactEvidenceTest, IgnoresPreexistingDarkMarksBehindHoveringPen) {
    const auto result = replayEvidence(false, true);
    EXPECT_TRUE(result.visible);
    EXPECT_LT(result.last_score, 0.55F);
}

}  // namespace
