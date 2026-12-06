#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

#include "core/frame.hpp"
#include "core/geometry.hpp"
#include "core/homography.hpp"
#include "paper/edge_quad_tracker.hpp"

namespace drawremake {

enum class PaperStatus {
    Lost,
    Detecting,
    Locked,
    Degraded,
};

std::string_view toString(PaperStatus status);

struct PaperState {
    PaperStatus status = PaperStatus::Lost;
    std::uint64_t sequence = 0;
    TimestampNs timestamp_ns = 0;
    Quad corners_image{};
    std::optional<Homography> image_to_normalized;
    float confidence = 0.0F;
};

struct PaperTrackerConfig {
    std::optional<Quad> fixed_corners_normalized;
    // Manual calibration that is then followed edge by edge; overrides automatic detection.
    std::optional<Quad> calibrated_corners_normalized;
    EdgeQuadTrackerConfig edge_tracking;
    int detection_width = 480;
    float min_area_fraction = 0.08F;
    // A contour covering essentially the entire frame is a segmentation failure (e.g. Otsu on a
    // featureless image), never a sheet. Keep it below 1.0 so a real sheet hugging the border still
    // passes.
    float max_area_fraction = 0.92F;
    int consecutive_detections_required = 3;
    // While locked, re-run full detection only every Nth frame and when the confident pad is
    // being written on; the rest of the time the previous quad is republished untouched.
    int detection_interval_frames = 5;
    int max_coast_frames = 15;
    float temporal_smoothing_alpha = 0.35F;
    float max_smoothing_jump_px = 30.0F;
};

class PaperTracker {
public:
    PaperTracker() = default;
    explicit PaperTracker(PaperTrackerConfig config) : config_(config) {}

    [[nodiscard]] PaperState update(const FramePacket& frame);

    // Optional hint from the paper-side consumer: lets detection stay on its slow cadence while
    // a stroke is confirmed and drop back to per-frame detection when nothing is being written.
    void notifyPenTipNormalized(const std::optional<Point2f>& tip_normalized) {
        pen_tip_normalized_ = tip_normalized;
    }

private:
    [[nodiscard]] PaperState updateCalibrated(const FramePacket& frame);

    PaperTrackerConfig config_;
    Quad previous_corners_{};
    std::optional<Homography> previous_homography_;
    bool has_previous_corners_ = false;
    int consecutive_detections_ = 0;
    int missed_frames_ = 0;
    int frames_since_detection_ = 0;
    bool has_last_detection_confidence_ = false;
    float last_detection_confidence_ = 0.0F;
    std::optional<Point2f> pen_tip_normalized_;
};

}  // namespace drawremake
