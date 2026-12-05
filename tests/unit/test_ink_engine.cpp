#include <gtest/gtest.h>

#include <cstdint>

#include "contact/contact_classifier.hpp"
#include "ink/ink_engine.hpp"
#include "tracking/pen_tracker.hpp"

namespace {

using drawremake::ContactAssessment;
using drawremake::ContactState;
using drawremake::InkEngine;
using drawremake::PenObservation;
using drawremake::PenTrackingState;
using drawremake::Point2f;

PenObservation pen(std::uint64_t sequence, Point2f normalized, bool visible = true,
                   PenTrackingState status = PenTrackingState::Tracking) {
    PenObservation observation;
    observation.sequence = sequence;
    observation.timestamp_ns = static_cast<drawremake::TimestampNs>(sequence) * 16'666'666;
    observation.status = status;
    observation.tip_normalized = normalized;
    observation.tip_visible = visible;
    observation.confidence = 0.9F;
    return observation;
}

ContactAssessment contact(std::uint64_t sequence, ContactState state, bool committed) {
    ContactAssessment assessment;
    assessment.sequence = sequence;
    assessment.timestamp_ns = static_cast<drawremake::TimestampNs>(sequence) * 16'666'666;
    assessment.state = state;
    assessment.touch_committed = committed;
    assessment.touch_probability = committed ? 0.9F : 0.1F;
    assessment.confidence = 0.9F;
    return assessment;
}

TEST(InkEngineTest, CommitsOnlyVisibleTouchPointsIntoActiveStroke) {
    InkEngine ink;
    ink.update(pen(0, {0.10F, 0.10F}), contact(0, ContactState::Touch, true));
    ink.update(pen(1, {0.12F, 0.12F}), contact(1, ContactState::Touch, true));
    ink.update(pen(2, {0.20F, 0.20F}), contact(2, ContactState::Uncertain, false));
    ink.update(pen(3, {0.21F, 0.21F}), contact(3, ContactState::Hover, false));

    const auto strokes = ink.strokes();
    ASSERT_EQ(strokes.size(), 1U);
    ASSERT_EQ(strokes[0].points.size(), 2U);
    EXPECT_NEAR(strokes[0].points[0].position_normalized.x, 0.10F, 1e-6F);
    EXPECT_NEAR(strokes[0].points[1].position_normalized.y, 0.12F, 1e-6F);
}

TEST(InkEngineTest, StartsNewStrokeAfterContactGap) {
    InkEngine ink;
    ink.update(pen(0, {0.10F, 0.10F}), contact(0, ContactState::Touch, true));
    ink.update(pen(1, {0.20F, 0.20F}), contact(1, ContactState::Hover, false));
    ink.update(pen(2, {0.30F, 0.30F}), contact(2, ContactState::Touch, true));

    const auto strokes = ink.strokes();
    ASSERT_EQ(strokes.size(), 2U);
    EXPECT_EQ(strokes[0].points.size(), 1U);
    EXPECT_EQ(strokes[1].points.size(), 1U);
    EXPECT_FALSE(strokes[0].active);
    EXPECT_TRUE(strokes[1].active);
}

TEST(InkEngineTest, RejectsCoastingAndLowConfidencePointsEvenWhenTouchIsCommitted) {
    InkEngine ink;
    auto coasting = pen(0, {0.10F, 0.10F}, false, PenTrackingState::Coasting);
    ink.update(coasting, contact(0, ContactState::Touch, true));

    auto weak = pen(1, {0.11F, 0.11F});
    weak.confidence = 0.05F;
    ink.update(weak, contact(1, ContactState::Touch, true));

    EXPECT_TRUE(ink.strokes().empty());
}

TEST(InkEngineTest, SuppressesSubPixelDuplicateNormalizedPoints) {
    InkEngine ink;
    ink.update(pen(0, {0.10F, 0.10F}), contact(0, ContactState::Touch, true));
    ink.update(pen(1, {0.1002F, 0.1001F}), contact(1, ContactState::Touch, true));
    ink.update(pen(2, {0.1030F, 0.1030F}), contact(2, ContactState::Touch, true));

    ASSERT_EQ(ink.strokes().size(), 1U);
    EXPECT_EQ(ink.strokes()[0].points.size(), 2U);
}

}  // namespace
