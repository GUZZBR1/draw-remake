#include "contact/contact_classifier.hpp"

#include <algorithm>
#include <cmath>

namespace drawremake {

std::string_view toString(ContactState state) {
    switch (state) {
        case ContactState::Hover:
            return "hover";
        case ContactState::Touch:
            return "touch";
        case ContactState::Uncertain:
            return "uncertain";
    }
    return "unknown";
}

ContactAssessment ContactClassifier::update(const ContactFeatures& features) {
    ContactAssessment assessment;
    assessment.sequence = features.sequence;
    assessment.timestamp_ns = features.timestamp_ns;

    const float evidence_confidence = std::clamp(features.evidence_confidence, 0.0F, 1.0F);
    if (!features.pen_visible || evidence_confidence < config_.min_evidence_confidence) {
        state_ = ContactState::Uncertain;
        touch_run_ = 0;
        hover_run_ = 0;
        assessment.state = state_;
        assessment.touch_probability = 0.0F;
        assessment.confidence = evidence_confidence * 0.3F;
        assessment.touch_committed = false;
        return assessment;
    }

    const float score = std::clamp(features.touch_score, 0.0F, 1.0F);
    if (!has_probability_) {
        touch_probability_ = score;
        has_probability_ = true;
    } else {
        const float alpha = std::clamp(config_.probability_smoothing, 0.0F, 1.0F);
        touch_probability_ = alpha * score + (1.0F - alpha) * touch_probability_;
    }

    if (score >= config_.touch_enter_threshold) {
        ++touch_run_;
        hover_run_ = 0;
    } else if (score <= config_.touch_exit_threshold) {
        ++hover_run_;
        touch_run_ = 0;
    } else {
        touch_run_ = 0;
        hover_run_ = 0;
    }

    if (state_ != ContactState::Touch && touch_run_ >= std::max(1, config_.min_touch_frames)) {
        state_ = ContactState::Touch;
    } else if (state_ != ContactState::Hover && hover_run_ >= std::max(1, config_.min_hover_frames)) {
        state_ = ContactState::Hover;
    }

    const float evidence_strength = state_ == ContactState::Touch
                                        ? score
                                        : state_ == ContactState::Hover ? 1.0F - score : 0.35F;
    assessment.state = state_;
    assessment.touch_probability = std::max(touch_probability_, features.new_ink_score * 0.4F);
    assessment.confidence = evidence_confidence * (0.55F + 0.45F * std::clamp(evidence_strength, 0.0F, 1.0F));
    assessment.touch_committed = state_ == ContactState::Touch;
    return assessment;
}

}  // namespace drawremake
