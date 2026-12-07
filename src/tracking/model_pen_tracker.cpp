#include "tracking/model_pen_tracker.hpp"

#include <algorithm>
#include <cmath>

namespace drawremake {
namespace {

TipRegion clip(int x0, int y0, int x1, int y1, const FramePacket& frame) {
    x0 = std::clamp(x0, 0, frame.width);
    y0 = std::clamp(y0, 0, frame.height);
    x1 = std::clamp(x1, 0, frame.width);
    y1 = std::clamp(y1, 0, frame.height);
    return {x0, y0, x1 - x0, y1 - y0};
}

TipRegion paperRegion(const FramePacket& frame, const PaperState& paper, int margin) {
    float x0 = paper.corners_image[0].x;
    float y0 = paper.corners_image[0].y;
    float x1 = x0;
    float y1 = y0;
    for (const auto& corner : paper.corners_image) {
        x0 = std::min(x0, corner.x);
        y0 = std::min(y0, corner.y);
        x1 = std::max(x1, corner.x);
        y1 = std::max(y1, corner.y);
    }
    return clip(static_cast<int>(x0) - margin, static_cast<int>(y0) - margin, static_cast<int>(x1) + margin,
                static_cast<int>(y1) + margin, frame);
}

}  // namespace

void ModelPenTracker::loseTip() {
    last_tip_.reset();
    if (roi_model_ != nullptr) {
        roi_model_->reset();
    }
}

PenObservation ModelPenTracker::update(const FramePacket& frame, const PaperState& paper) {
    PenObservation observation;
    observation.sequence = frame.sequence;
    observation.timestamp_ns = frame.timestamp_ns;
    if (!frame.isValid() || !paper.image_to_normalized.has_value()) {
        loseTip();
        return observation;
    }

    std::optional<TipPeak> peak;
    if (last_tip_.has_value()) {
        const int roi_size = roi_model_ != nullptr ? config_.roi_model_size_px : config_.roi_size_px;
        const int half = roi_size / 2;
        const int x0 = std::clamp(static_cast<int>(std::lround(last_tip_->x)) - half, 0,
                                  std::max(0, frame.width - roi_size));
        const int y0 = std::clamp(static_cast<int>(std::lround(last_tip_->y)) - half, 0,
                                  std::max(0, frame.height - roi_size));
        TipModel& local_model = roi_model_ != nullptr ? *roi_model_ : model_;
        peak = local_model.locate(frame, clip(x0, y0, x0 + roi_size, y0 + roi_size, frame));
    }
    if (!peak.has_value() || peak->score < config_.min_score) {
        peak = model_.locate(frame, paperRegion(frame, paper, config_.paper_margin_px));
    }
    if (!peak.has_value() || peak->score < config_.min_score) {
        observation.confidence = peak.has_value() ? peak->score : 0.0F;
        loseTip();
        return observation;
    }

    const bool continuous = last_tip_.has_value() && std::hypot(peak->tip_image.x - last_tip_->x,
                                                                peak->tip_image.y - last_tip_->y) <= config_.max_step_px;
    last_tip_ = peak->tip_image;
    observation.status = continuous ? PenTrackingState::Tracking : PenTrackingState::Acquiring;
    observation.tip_image = peak->tip_image;
    observation.tip_image_raw = peak->tip_image;
    observation.tip_normalized = paper.image_to_normalized->apply(peak->tip_image);
    observation.tip_visible = true;
    observation.confidence = peak->score;
    observation.contact_probability = peak->contact_probability;
    return observation;
}

}  // namespace drawremake
