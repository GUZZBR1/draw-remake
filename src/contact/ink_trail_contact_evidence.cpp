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

}  // namespace

void InkTrailContactEvidenceExtractor::reset() {
    previous_tip_image_.reset();
    last_direction_ = {1.0F, 0.0F};
    has_direction_ = false;
    previous_gray_.clear();
    previous_width_ = 0;
    previous_height_ = 0;
}

ContactFeatures InkTrailContactEvidenceExtractor::extract(const FramePacket& frame, const PenObservation& pen) {
    ContactFeatures features;
    features.sequence = frame.sequence;
    features.timestamp_ns = frame.timestamp_ns;
    features.pen_visible = pen.tip_visible && pen.tip_image.has_value();
    if (!features.pen_visible || !frame.isValid()) {
        previous_tip_image_.reset();
        has_direction_ = false;
        novelty_memory_ = 0.0F;
        return features;
    }

    const Point2f tip = *pen.tip_image;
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
            sample.y >= static_cast<float>(gray.rows)) {
            continue;
        }
        ++valid_samples;
        const float minimum = minimumIntensityNear(gray, sample, std::max(0, config_.sample_radius_px));
        float previous_minimum = 255.0F;
        if (!previous_gray_.empty() && previous_width_ == gray.cols && previous_height_ == gray.rows) {
            const cv::Mat previous(previous_height_, previous_width_, CV_8UC1,
                                   const_cast<unsigned char*>(previous_gray_.data()));
            previous_minimum = minimumIntensityNear(previous, sample, std::max(0, config_.sample_radius_px));
        }
        const float intensity_drop = previous_minimum - minimum;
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

    previous_width_ = gray.cols;
    previous_height_ = gray.rows;
    previous_gray_.resize(static_cast<std::size_t>(gray.cols) * static_cast<std::size_t>(gray.rows));
    for (int y = 0; y < gray.rows; ++y) {
        std::memcpy(previous_gray_.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(gray.cols),
                    gray.ptr<unsigned char>(y), static_cast<std::size_t>(gray.cols));
    }

    const float dark_ratio = static_cast<float>(dark_samples) / static_cast<float>(valid_samples);
    const float mean_darkness = darkness_sum / static_cast<float>(valid_samples);
    const float instantaneous_novelty = std::clamp(0.65F * dark_ratio + 0.35F * maximum_novelty, 0.0F, 1.0F);
    novelty_memory_ = std::max(instantaneous_novelty, novelty_memory_ * 0.94F);
    (void)mean_darkness;
    features.touch_score = 0.0F;
    features.new_ink_score = novelty_memory_;
    features.evidence_confidence = std::clamp(0.25F + 0.55F * static_cast<float>(valid_samples) /
                                                        static_cast<float>(std::max(1, config_.sample_count)),
                                              0.0F, 0.8F);
    return features;
}

}  // namespace drawremake
