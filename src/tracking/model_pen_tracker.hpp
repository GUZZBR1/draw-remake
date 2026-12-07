#pragma once

#include <optional>

#include "core/frame.hpp"
#include "core/geometry.hpp"
#include "tracking/pen_tracker.hpp"

namespace drawremake {

// Search window in full-resolution image pixels.
struct TipRegion {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

struct TipPeak {
    Point2f tip_image{};
    float score = 0.0F;
    std::optional<float> contact_probability;
};

class TipModel {
public:
    virtual ~TipModel() = default;
    // Strongest writing-tip response inside the region; nullopt when it cannot be evaluated.
    [[nodiscard]] virtual std::optional<TipPeak> locate(const FramePacket& frame, const TipRegion& region) = 0;
    // Drops temporal state (e.g. the previous frame of a two-frame model). Called when the tracker
    // stops invoking the model, so a later call never pairs the current frame with a pre-gap one.
    virtual void reset() {}
};

struct ModelPenTrackerConfig {
    float min_score = 0.5F;
    int roi_size_px = 256;
    int roi_model_size_px = 128;
    int paper_margin_px = 40;
    // Two consecutive detections must agree within this distance before tracking is claimed.
    float max_step_px = 90.0F;
};

// Tracking by detection. Without model evidence in the current frame the tip is reported
// lost: no extrapolated or remembered position is ever published.
class ModelPenTracker : public PenObserver {
public:
    explicit ModelPenTracker(TipModel& model, ModelPenTrackerConfig config = {}, TipModel* roi_model = nullptr)
        : model_(model), config_(config), roi_model_(roi_model) {}

    [[nodiscard]] PenObservation update(const FramePacket& frame, const PaperState& paper) override;

private:
    TipModel& model_;
    ModelPenTrackerConfig config_;
    TipModel* roi_model_ = nullptr;
    std::optional<Point2f> last_tip_;

    void loseTip();
};

}  // namespace drawremake
