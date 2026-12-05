#pragma once

#include <optional>
#include <vector>

#include "contact/contact_classifier.hpp"
#include "core/frame.hpp"
#include "core/geometry.hpp"
#include "tracking/pen_tracker.hpp"

namespace drawremake {

struct InkTrailEvidenceConfig {
    int sample_count = 4;
    float first_trailing_distance_px = 6.0F;
    float trailing_spacing_px = 3.0F;
    int sample_radius_px = 2;
    float dark_threshold = 145.0F;
    float light_threshold = 205.0F;
    float min_direction_length_px = 1.0F;
};

class InkTrailContactEvidenceExtractor final : public ContactEvidenceExtractor {
public:
    InkTrailContactEvidenceExtractor() = default;
    explicit InkTrailContactEvidenceExtractor(InkTrailEvidenceConfig config) : config_(config) {}

    [[nodiscard]] ContactFeatures extract(const FramePacket& frame, const PenObservation& pen) override;
    void reset();

private:
    InkTrailEvidenceConfig config_;
    std::optional<Point2f> previous_tip_image_;
    Point2f last_direction_{1.0F, 0.0F};
    bool has_direction_ = false;
    std::vector<unsigned char> previous_gray_;
    int previous_width_ = 0;
    int previous_height_ = 0;
    float novelty_memory_ = 0.0F;
};

}  // namespace drawremake
