#pragma once

#include <cstdint>
#include <string_view>

#include "core/frame.hpp"
#include "core/geometry.hpp"

namespace drawremake {

struct PenObservation;

enum class ContactState {
    Hover,
    Touch,
    Uncertain,
};

std::string_view toString(ContactState state);

struct ContactFeatures {
    std::uint64_t sequence = 0;
    TimestampNs timestamp_ns = 0;
    bool pen_visible = false;
    float touch_score = 0.0F;
    float new_ink_score = 0.0F;
    float new_ink_confidence = 0.0F;
    float shadow_score = 0.0F;
    float shadow_confidence = 0.0F;
    float micro_motion_score = 0.0F;
    float micro_motion_confidence = 0.0F;
    float geometry_score = 0.0F;
    float geometry_confidence = 0.0F;
    float evidence_confidence = 0.0F;
};

struct ContactAssessment {
    ContactState state = ContactState::Uncertain;
    std::uint64_t sequence = 0;
    TimestampNs timestamp_ns = 0;
    float touch_probability = 0.0F;
    float confidence = 0.0F;
    bool touch_committed = false;
};

class ContactEvidenceExtractor {
public:
    virtual ~ContactEvidenceExtractor() = default;
    [[nodiscard]] virtual ContactFeatures extract(const FramePacket& frame, const PenObservation& pen) = 0;
};

struct ContactClassifierConfig {
    float touch_enter_threshold = 0.65F;
    float touch_exit_threshold = 0.35F;
    int min_touch_frames = 2;
    int min_hover_frames = 2;
    float min_evidence_confidence = 0.25F;
    float probability_smoothing = 0.45F;
};

class ContactClassifier {
public:
    ContactClassifier() = default;
    explicit ContactClassifier(ContactClassifierConfig config) : config_(config) {}

    [[nodiscard]] ContactAssessment update(const ContactFeatures& features);

private:
    ContactClassifierConfig config_;
    ContactState state_ = ContactState::Uncertain;
    float touch_probability_ = 0.0F;
    bool has_probability_ = false;
    int touch_run_ = 0;
    int hover_run_ = 0;
};

}  // namespace drawremake
