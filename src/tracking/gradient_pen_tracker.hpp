#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "tracking/pen_tracker.hpp"

namespace drawremake {

struct GradientPenTrackerConfig {
    // The tracker follows a tip it was given; it has no detector. Image pixels, first frame to follow.
    std::uint64_t seed_sequence = 0;
    Point2f seed_tip_image{};
    int patch_px = 64;          // LK window, level 0
    int pyramid_levels = 3;
    int lk_iterations = 6;
    int axis_radius_px = 24;
    int tip_search_px = 0;
    float min_lk_texture = 20.0F;   // min eigenvalue of the per-pixel gradient tensor
    float max_lk_residual = 0.30F;  // normalized gt energy after convergence
    float min_axis_coherence = 0.0F;
    float min_confidence = 0.10F;
    float lambda_image = 1.0F;
    float lambda_motion = 0.02F;
};

// Linha B: Gx/Gy/Gt Lucas-Kanade on a local patch + structure-tensor pen axis + tip at the axis end.
// No full-frame work, no extrapolation: when evidence is weak the tip is reported lost and stays lost.
class GradientPenTracker : public PenObserver {
public:
    explicit GradientPenTracker(GradientPenTrackerConfig config = {}) : config_(config) {}

    [[nodiscard]] PenObservation update(const FramePacket& frame, const PaperState& paper) override;

    // External evidence (e.g. the neural line) re-anchors the tracker at the next update().
    void reseed(Point2f tip_image) { pending_seed_ = tip_image; }

private:
    GradientPenTrackerConfig config_;
    std::optional<Point2f> pending_seed_;
    bool tracking_ = false;
    bool seeded_ = false;
    Point2f tip_{};
    Point2f axis_{};  // unit vector from tip toward the pen body
    std::vector<float> prev_patch_;  // patch_px^2 gray, centered at (prev_x_, prev_y_)
    int prev_x_ = 0;
    int prev_y_ = 0;
};

}  // namespace drawremake
