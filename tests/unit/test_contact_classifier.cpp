#include <gtest/gtest.h>

#include <cstdint>

#include "contact/contact_classifier.hpp"

namespace {

using drawremake::ContactAssessment;
using drawremake::ContactClassifier;
using drawremake::ContactClassifierConfig;
using drawremake::ContactFeatures;
using drawremake::ContactState;

ContactFeatures features(std::uint64_t sequence, float score, bool visible = true, float evidence_confidence = 1.0F) {
    ContactFeatures result;
    result.sequence = sequence;
    result.timestamp_ns = static_cast<drawremake::TimestampNs>(sequence) * 16'666'666;
    result.pen_visible = visible;
    result.touch_score = score;
    result.evidence_confidence = evidence_confidence;
    return result;
}

TEST(ContactClassifierTest, StartsUncertainAndRequiresTemporalEvidenceForTouch) {
    ContactClassifier classifier;
    const auto initial = classifier.update(features(0, 0.95F));
    EXPECT_EQ(initial.state, ContactState::Uncertain);

    const auto confirmed = classifier.update(features(1, 0.95F));
    EXPECT_EQ(confirmed.state, ContactState::Touch);
    EXPECT_GT(confirmed.touch_probability, 0.6F);
    EXPECT_GT(confirmed.confidence, 0.5F);
}

TEST(ContactClassifierTest, UsesHysteresisBeforeLeavingTouch) {
    ContactClassifier classifier;
    const auto ignored = classifier.update(features(0, 0.95F));
    (void)ignored;
    ASSERT_EQ(classifier.update(features(1, 0.95F)).state, ContactState::Touch);

    EXPECT_EQ(classifier.update(features(2, 0.50F)).state, ContactState::Touch);
    EXPECT_EQ(classifier.update(features(3, 0.20F)).state, ContactState::Touch);
    EXPECT_EQ(classifier.update(features(4, 0.15F)).state, ContactState::Hover);
}

TEST(ContactClassifierTest, InvisibleOrLowConfidenceEvidenceBecomesUncertainWithoutTouch) {
    ContactClassifier classifier;
    const auto ignored = classifier.update(features(0, 0.95F));
    (void)ignored;
    ASSERT_EQ(classifier.update(features(1, 0.95F)).state, ContactState::Touch);

    const auto invisible = classifier.update(features(2, 0.95F, false));
    EXPECT_EQ(invisible.state, ContactState::Uncertain);
    EXPECT_FALSE(invisible.touch_committed);

    const auto weak = classifier.update(features(3, 0.95F, true, 0.1F));
    EXPECT_EQ(weak.state, ContactState::Uncertain);
    EXPECT_FALSE(weak.touch_committed);
}

}  // namespace
