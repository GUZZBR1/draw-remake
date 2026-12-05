#include "contact/composite_contact_evidence.hpp"

#include "tracking/pen_tracker.hpp"

#include <algorithm>

namespace drawremake {
namespace {

void accumulateIndependent(const float score, const float confidence, float& weighted_sum, float& weight_sum) {
    const float weight = std::clamp(confidence, 0.0F, 1.0F);
    if (weight <= 0.0F) {
        return;
    }
    weighted_sum += std::clamp(score, 0.0F, 1.0F) * weight;
    weight_sum += weight;
}

}  // namespace

ContactFeatures CompositeContactEvidenceExtractor::extract(const FramePacket& frame, const PenObservation& pen) {
    ContactFeatures merged;
    merged.sequence = frame.sequence;
    merged.timestamp_ns = frame.timestamp_ns;
    merged.pen_visible = pen.tip_visible;

    float independent_weighted_sum = 0.0F;
    float independent_weight_sum = 0.0F;
    for (auto* extractor : extractors_) {
        const ContactFeatures part = extractor->extract(frame, pen);
        merged.pen_visible = merged.pen_visible || part.pen_visible;
        merged.new_ink_score = std::max(merged.new_ink_score, part.new_ink_score);
        merged.new_ink_confidence = std::max(merged.new_ink_confidence, part.new_ink_confidence);
        merged.shadow_score = std::max(merged.shadow_score, part.shadow_score);
        merged.shadow_confidence = std::max(merged.shadow_confidence, part.shadow_confidence);
        merged.micro_motion_score = std::max(merged.micro_motion_score, part.micro_motion_score);
        merged.micro_motion_confidence = std::max(merged.micro_motion_confidence, part.micro_motion_confidence);
        merged.geometry_score = std::max(merged.geometry_score, part.geometry_score);
        merged.geometry_confidence = std::max(merged.geometry_confidence, part.geometry_confidence);
        accumulateIndependent(part.shadow_score, part.shadow_confidence, independent_weighted_sum, independent_weight_sum);
        accumulateIndependent(part.micro_motion_score, part.micro_motion_confidence, independent_weighted_sum, independent_weight_sum);
        accumulateIndependent(part.geometry_score, part.geometry_confidence, independent_weighted_sum, independent_weight_sum);
    }

    if (independent_weight_sum > 0.0F) {
        merged.touch_score = independent_weighted_sum / independent_weight_sum;
        merged.evidence_confidence = std::clamp(independent_weight_sum / 2.0F, 0.0F, 1.0F);
    } else {
        merged.touch_score = 0.0F;
        merged.evidence_confidence = 0.0F;
    }
    return merged;
}

}  // namespace drawremake
