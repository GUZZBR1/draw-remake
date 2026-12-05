#include "contact/ink_trail_contact_evidence.hpp"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <cstring>

namespace drawremake {
namespace {

cv::Mat grayscale(const FramePacket& frame) {
    const int type = frame.format == PixelFormat::Gray8 ? CV_8UC1 : CV_8UC3;
    const cv::Mat view(frame.height, frame.width, type, const_cast<std::byte*>(frame.data()),
                       static_cast<std::size_t>(frame.stride_bytes));
    if (frame.format == PixelFormat::Gray8) {
        return view.clone();
    }
    cv::Mat gray;
    cv::cvtColor(view, gray, frame.format == PixelFormat::Bgr8 ? cv::COLOR_BGR2GRAY : cv::COLOR_RGB2GRAY);
    return gray;
}

float minimumIntensityNear(const cv::Mat& gray, const Point2f& center, const int radius) {
    const int cx = static_cast<int>(std::lround(center.x));
    const int cy = static_cast<int>(std::lround(center.y));
    const int x0 = std::max(0, cx - radius);
    const int y0 = std::max(0, cy - radius);
    const int x1 = std::min(gray.cols - 1, cx + radius);
    const int y1 = std::min(gray.rows - 1, cy + radius);
    if (x1 < x0 || y1 < y0) {
        return 255.0F;
    }

    int minimum = 255;
    for (int y = y0; y <= y1; ++y) {
        const auto* row = gray.ptr<unsigned char>(y);
        for (int x = x0; x <= x1; ++x) {
            minimum = std::min(minimum, static_cast<int>(row[x]));
        }
    }
    return static_cast<float>(minimum);
}


bool insidePenShaftMask(const Point2f& sample,
                        const Point2f& tip,
                        const std::optional<Point2f>& axis,
                        const float mask_radius,
                        const float mask_length) {
    if (!axis.has_value()) {
        return false;
    }
    const float axis_length = std::hypot(axis->x, axis->y);
    if (axis_length < 1.0e-4F) {
        return false;
    }
    const float ux = axis->x / axis_length;
    const float uy = axis->y / axis_length;
    const float dx = sample.x - tip.x;
    const float dy = sample.y - tip.y;
    const float along = dx * ux + dy * uy;
    if (along < 0.0F || along > mask_length) {
        return false;
    }
    const float perpendicular = std::abs(dx * uy - dy * ux);
    return perpendicular <= mask_radius;
}

}  // namespace

void InkTrailContactEvidenceExtractor::reset() {
    previous_tip_image_.reset();
    last_direction_ = {1.0F, 0.0F};
    has_direction_ = false;
    gray_history_.clear();
}

ContactFeatures InkTrailContactEvidenceExtractor::extract(const FramePacket& frame, const PenObservation& pen) {
    ContactFeatures features;
    features.sequence = frame.sequence;
    features.timestamp_ns = frame.timestamp_ns;
    const auto measurement_tip = pen.tip_image_raw.has_value() ? pen.tip_image_raw : pen.tip_image;
    features.pen_visible = pen.tip_visible && measurement_tip.has_value();
    if (!features.pen_visible || !frame.isValid()) {
        previous_tip_image_.reset();
        has_direction_ = false;
        novelty_memory_ = 0.0F;
        return features;
    }

    const Point2f tip = *measurement_tip;
    if (previous_tip_image_.has_value()) {
        const float dx = tip.x - previous_tip_image_->x;
        const float dy = tip.y - previous_tip_image_->y;
        const float length = std::hypot(dx, dy);
        if (length >= config_.min_direction_length_px) {
            last_direction_ = {dx / length, dy / length};
            has_direction_ = true;
        }
    }
    previous_tip_image_ = tip;

    if (!has_direction_) {
        features.touch_score = 0.0F;
        features.evidence_confidence = 0.0F;
        return features;
    }

    const cv::Mat gray = grayscale(frame);
    int dark_samples = 0;
    int valid_samples = 0;
    float darkness_sum = 0.0F;
    float maximum_novelty = 0.0F;
    for (int index = 0; index < std::max(1, config_.sample_count); ++index) {
        const float distance = config_.first_trailing_distance_px +
                               static_cast<float>(index) * config_.trailing_spacing_px;
        const Point2f sample{tip.x - last_direction_.x * distance, tip.y - last_direction_.y * distance};
        if (sample.x < 0.0F || sample.y < 0.0F || sample.x >= static_cast<float>(gray.cols) ||
            sample.y >= static_cast<float>(gray.rows) ||
            insidePenShaftMask(sample, tip, pen.axis_image, config_.pen_mask_radius_px, config_.pen_mask_length_px)) {
            continue;
        }
        ++valid_samples;
        const float minimum = minimumIntensityNear(gray, sample, std::max(0, config_.sample_radius_px));
        float reference_minimum = 255.0F;
        if (!gray_history_.empty() && gray_history_.front().width == gray.cols &&
            gray_history_.front().height == gray.rows) {
            const auto& reference = gray_history_.front();
            const cv::Mat reference_view(reference.height, reference.width, CV_8UC1,
                                         const_cast<unsigned char*>(reference.pixels.data()));
            reference_minimum = minimumIntensityNear(reference_view, sample, std::max(0, config_.sample_radius_px));
        }
        const float intensity_drop = reference_minimum - minimum;
        const float novelty = std::clamp((intensity_drop - 60.0F) / 120.0F, 0.0F, 1.0F);
        if (minimum <= config_.dark_threshold && novelty > 0.0F) {
            ++dark_samples;
        }
        darkness_sum += novelty;
        maximum_novelty = std::max(maximum_novelty, novelty);
    }

    if (valid_samples == 0) {
        features.touch_score = 0.0F;
        features.evidence_confidence = 0.0F;
        return features;
    }

    GrayHistoryEntry history_entry;
    history_entry.width = gray.cols;
    history_entry.height = gray.rows;
    history_entry.pixels.resize(static_cast<std::size_t>(gray.cols) * static_cast<std::size_t>(gray.rows));
    for (int y = 0; y < gray.rows; ++y) {
        std::memcpy(history_entry.pixels.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(gray.cols),
                    gray.ptr<unsigned char>(y), static_cast<std::size_t>(gray.cols));
    }
    gray_history_.push_back(std::move(history_entry));
    while (static_cast<int>(gray_history_.size()) > std::max(2, config_.reference_history_frames)) {
        gray_history_.pop_front();
    }

    const float dark_ratio = static_cast<float>(dark_samples) / static_cast<float>(valid_samples);
    const float mean_darkness = darkness_sum / static_cast<float>(valid_samples);
    const float instantaneous_novelty = std::clamp(0.65F * dark_ratio + 0.35F * maximum_novelty, 0.0F, 1.0F);
    novelty_memory_ = std::max(instantaneous_novelty, novelty_memory_ * 0.94F);
    (void)mean_darkness;
    features.touch_score = 0.0F;
    features.new_ink_score = novelty_memory_;
    features.new_ink_confidence = std::clamp(0.25F + 0.55F * static_cast<float>(valid_samples) /
                                                        static_cast<float>(std::max(1, config_.sample_count)),
                                              0.0F, 0.8F);
    features.evidence_confidence = features.new_ink_confidence;
    return features;
}

}  // namespace drawremake
