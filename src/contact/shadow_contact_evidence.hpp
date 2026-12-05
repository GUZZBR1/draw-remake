#pragma once

#include "contact/contact_classifier.hpp"
#include "core/geometry.hpp"
#include "tracking/pen_tracker.hpp"

namespace drawremake {

struct ShadowEvidenceConfig {
    Point2f shadow_direction_image{0.72F, 0.42F};
    float max_separation_px = 32.0F;
    float scan_step_px = 2.0F;
    int sample_radius_px = 2;
    float expected_shadow_width_px = 10.0F;
    float shadow_dark_floor = 85.0F;
    float shadow_light_ceiling = 175.0F;
};

class ShadowContactEvidenceExtractor final : public ContactEvidenceExtractor {
public:
    ShadowContactEvidenceExtractor() = default;
    explicit ShadowContactEvidenceExtractor(ShadowEvidenceConfig config) : config_(config) {}

    [[nodiscard]] ContactFeatures extract(const FramePacket& frame, const PenObservation& pen) override;

private:
    ShadowEvidenceConfig config_;
};

}  // namespace drawremake
