#include <gtest/gtest.h>

#include "capture/synthetic_frame_source.hpp"
#include "contact/composite_contact_evidence.hpp"
#include "contact/ink_trail_contact_evidence.hpp"
#include "contact/shadow_contact_evidence.hpp"
#include "paper/paper_tracker.hpp"
#include "tracking/pen_tracker.hpp"

namespace {

using drawremake::CompositeContactEvidenceExtractor;
using drawremake::InkTrailContactEvidenceExtractor;
using drawremake::PaperTracker;
using drawremake::PenTracker;
using drawremake::PenTrackerConfig;
using drawremake::ShadowContactEvidenceExtractor;
using drawremake::SyntheticFrameSource;
using drawremake::SyntheticSceneSpec;

float lastShadowScore(bool touching) {
    SyntheticSceneSpec spec;
    spec.frame_count = 6;
    spec.pen_enabled = true;
    spec.pen_contact_enabled = touching;
    spec.shadow_enabled = true;
    SyntheticFrameSource source(spec);
    PaperTracker paper_tracker;
    PenTrackerConfig pen_config;
    pen_config.assisted_tip_normalized = spec.pen_start_normalized;
    PenTracker pen_tracker(pen_config);
    ShadowContactEvidenceExtractor extractor;

    float score = 0.0F;
    while (const auto frame = source.next()) {
        const auto paper = paper_tracker.update(*frame);
        const auto pen = pen_tracker.update(*frame, paper);
        score = extractor.extract(*frame, pen).shadow_score;
    }
    return score;
}

TEST(ShadowContactEvidenceTest, CloseShadowIndicatesTouch) {
    EXPECT_GT(lastShadowScore(true), 0.60F);
}

TEST(ShadowContactEvidenceTest, SeparatedShadowIndicatesHover) {
    EXPECT_LT(lastShadowScore(false), 0.35F);
}

TEST(CompositeContactEvidenceTest, ShadowContributesButInkAloneDoesNotCreateIndependentTouchScore) {
    SyntheticSceneSpec spec;
    spec.frame_count = 8;
    spec.pen_enabled = true;
    spec.pen_contact_enabled = true;
    spec.shadow_enabled = true;
    spec.ink_enabled = true;
    SyntheticFrameSource source(spec);
    PaperTracker paper_tracker;
    PenTrackerConfig pen_config;
    pen_config.assisted_tip_normalized = spec.pen_start_normalized;
    PenTracker pen_tracker(pen_config);
    ShadowContactEvidenceExtractor shadow;
    InkTrailContactEvidenceExtractor ink;
    CompositeContactEvidenceExtractor composite;
    composite.addExtractor(&shadow);
    composite.addExtractor(&ink);

    float independent_score = 0.0F;
    float ink_score = 0.0F;
    while (const auto frame = source.next()) {
        const auto paper = paper_tracker.update(*frame);
        const auto pen = pen_tracker.update(*frame, paper);
        const auto evidence = composite.extract(*frame, pen);
        independent_score = evidence.touch_score;
        ink_score = evidence.new_ink_score;
    }

    EXPECT_GT(independent_score, 0.60F);
    EXPECT_GT(ink_score, 0.20F);
}

TEST(CompositeContactEvidenceTest, InkOnlyProducesNoIndependentTouchScore) {
    SyntheticSceneSpec spec;
    spec.frame_count = 8;
    spec.pen_enabled = true;
    spec.pen_contact_enabled = true;
    spec.shadow_enabled = false;
    spec.ink_enabled = true;
    SyntheticFrameSource source(spec);
    PaperTracker paper_tracker;
    PenTrackerConfig pen_config;
    pen_config.assisted_tip_normalized = spec.pen_start_normalized;
    PenTracker pen_tracker(pen_config);
    InkTrailContactEvidenceExtractor ink;
    CompositeContactEvidenceExtractor composite;
    composite.addExtractor(&ink);

    float independent_score = 1.0F;
    float ink_score = 0.0F;
    while (const auto frame = source.next()) {
        const auto paper = paper_tracker.update(*frame);
        const auto pen = pen_tracker.update(*frame, paper);
        const auto evidence = composite.extract(*frame, pen);
        independent_score = evidence.touch_score;
        ink_score = evidence.new_ink_score;
    }

    EXPECT_FLOAT_EQ(independent_score, 0.0F);
    EXPECT_GT(ink_score, 0.20F);
}

}  // namespace
