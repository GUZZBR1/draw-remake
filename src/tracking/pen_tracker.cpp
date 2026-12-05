#include "tracking/pen_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <opencv2/imgproc.hpp>

namespace drawremake {
namespace {

cv::Mat frameView(const FramePacket& frame) {
    const int type = frame.format == PixelFormat::Gray8 ? CV_8UC1 : CV_8UC3;
    return {frame.height, frame.width, type, const_cast<std::byte*>(frame.data()),
            static_cast<std::size_t>(frame.stride_bytes)};
}

cv::Mat grayImage(const FramePacket& frame) {
    const cv::Mat view = frameView(frame);
    cv::Mat gray;
    if (frame.format == PixelFormat::Gray8) {
        gray = view;
    } else if (frame.format == PixelFormat::Bgr8) {
        cv::cvtColor(view, gray, cv::COLOR_BGR2GRAY);
    } else {
        cv::cvtColor(view, gray, cv::COLOR_RGB2GRAY);
    }
    return gray;
}

bool extractTemplate(const cv::Mat& gray,
                     const Point2f& center,
                     const int radius,
                     const float min_stddev,
                     std::vector<unsigned char>& pixels,
                     int& width,
                     int& height) {
    if (radius < 3) {
        return false;
    }
    cv::Mat patch;
    cv::getRectSubPix(gray, cv::Size(radius * 2 + 1, radius * 2 + 1), cv::Point2f(center.x, center.y), patch);
    if (patch.empty() || patch.type() != CV_8UC1) {
        return false;
    }

    cv::Scalar mean;
    cv::Scalar stddev;
    cv::meanStdDev(patch, mean, stddev);
    if (stddev[0] < static_cast<double>(min_stddev)) {
        return false;
    }

    width = patch.cols;
    height = patch.rows;
    pixels.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
    for (int y = 0; y < height; ++y) {
        std::memcpy(pixels.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(width),
                    patch.ptr<unsigned char>(y), static_cast<std::size_t>(width));
    }
    return true;
}

float parabolicOffset(const float left, const float center, const float right) {
    const float denominator = left - 2.0F * center + right;
    if (std::abs(denominator) < 1.0e-6F) {
        return 0.0F;
    }
    return std::clamp(0.5F * (left - right) / denominator, -1.0F, 1.0F);
}

struct MatchResult {
    bool valid = false;
    Point2f center{};
    float score = 0.0F;
};

MatchResult matchTemplateInRoi(const cv::Mat& gray,
                               const std::vector<unsigned char>& template_pixels,
                               const int template_width,
                               const int template_height,
                               const Point2f& predicted_center,
                               const int search_radius) {
    MatchResult result;
    if (template_width <= 0 || template_height <= 0 || gray.cols < template_width || gray.rows < template_height) {
        return result;
    }

    const int template_radius_x = template_width / 2;
    const int template_radius_y = template_height / 2;
    const int margin_x = search_radius + template_radius_x;
    const int margin_y = search_radius + template_radius_y;
    const cv::Rect desired(static_cast<int>(std::lround(predicted_center.x)) - margin_x,
                           static_cast<int>(std::lround(predicted_center.y)) - margin_y,
                           margin_x * 2 + 1,
                           margin_y * 2 + 1);
    const cv::Rect image_bounds(0, 0, gray.cols, gray.rows);
    const cv::Rect roi_rect = desired & image_bounds;
    if (roi_rect.width < template_width + 2 || roi_rect.height < template_height + 2) {
        return result;
    }

    const cv::Mat roi = gray(roi_rect);
    cv::Mat template_image(template_height, template_width, CV_8UC1,
                           const_cast<unsigned char*>(template_pixels.data()));
    cv::Mat matches;
    cv::matchTemplate(roi, template_image, matches, cv::TM_CCOEFF_NORMED);

    double minimum = 0.0;
    double maximum = 0.0;
    cv::Point minimum_location;
    cv::Point maximum_location;
    cv::minMaxLoc(matches, &minimum, &maximum, &minimum_location, &maximum_location);
    if (!std::isfinite(maximum)) {
        return result;
    }

    float subpixel_x = 0.0F;
    float subpixel_y = 0.0F;
    if (maximum_location.x > 0 && maximum_location.x + 1 < matches.cols) {
        subpixel_x = parabolicOffset(matches.at<float>(maximum_location.y, maximum_location.x - 1),
                                     matches.at<float>(maximum_location.y, maximum_location.x),
                                     matches.at<float>(maximum_location.y, maximum_location.x + 1));
    }
    if (maximum_location.y > 0 && maximum_location.y + 1 < matches.rows) {
        subpixel_y = parabolicOffset(matches.at<float>(maximum_location.y - 1, maximum_location.x),
                                     matches.at<float>(maximum_location.y, maximum_location.x),
                                     matches.at<float>(maximum_location.y + 1, maximum_location.x));
    }

    result.valid = true;
    result.score = static_cast<float>(std::clamp(maximum, 0.0, 1.0));
    result.center = {static_cast<float>(roi_rect.x + maximum_location.x + template_radius_x) + subpixel_x,
                     static_cast<float>(roi_rect.y + maximum_location.y + template_radius_y) + subpixel_y};
    return result;
}

double frameDeltaSeconds(const TimestampNs newer, const TimestampNs older) {
    if (newer <= older) {
        return 0.0;
    }
    return static_cast<double>(newer - older) / 1.0e9;
}

std::optional<Point2f> normalizedFromImage(const PaperState& paper, const Point2f& image_point) {
    if (!paper.image_to_normalized.has_value()) {
        return std::nullopt;
    }
    return paper.image_to_normalized->apply(image_point);
}

}  // namespace

std::string_view toString(PenTrackingState status) {
    switch (status) {
        case PenTrackingState::Lost:
            return "lost";
        case PenTrackingState::Acquiring:
            return "acquiring";
        case PenTrackingState::Tracking:
            return "tracking";
        case PenTrackingState::Coasting:
            return "coasting";
        case PenTrackingState::Occluded:
            return "occluded";
    }
    return "unknown";
}

PenObservation PenTracker::update(const FramePacket& frame, const PaperState& paper) {
    PenObservation observation;
    observation.sequence = frame.sequence;
    observation.timestamp_ns = frame.timestamp_ns;
    if (!frame.isValid()) {
        initialized_ = false;
        return observation;
    }

    const cv::Mat gray = grayImage(frame);
    if (!initialized_) {
        if (!paper.image_to_normalized.has_value()) {
            return observation;
        }

        std::optional<Point2f> initial_tip;
        std::optional<Point2f> initial_normalized;
        bool automatically_acquired = false;
        float acquisition_confidence = 0.65F;
        if (config_.assisted_tip_normalized.has_value()) {
            const auto normalized_to_image = paper.image_to_normalized->inverted();
            if (!normalized_to_image.has_value()) {
                return observation;
            }
            initial_tip = normalized_to_image->apply(*config_.assisted_tip_normalized);
            initial_normalized = config_.assisted_tip_normalized;
        } else if (config_.automatic_acquisition) {
            const auto detection = detector_.detect(frame, paper);
            if (!detection.has_value()) {
                observation.status = PenTrackingState::Lost;
                return observation;
            }
            initial_tip = detection->tip_image;
            initial_normalized = normalizedFromImage(paper, detection->tip_image);
            automatically_acquired = true;
            acquisition_confidence = detection->confidence;
        } else {
            return observation;
        }

        if (!initial_tip.has_value() ||
            !extractTemplate(gray, *initial_tip, config_.template_radius, config_.min_template_stddev, template_pixels_,
                             template_width_, template_height_)) {
            observation.status = automatically_acquired ? PenTrackingState::Acquiring : PenTrackingState::Lost;
            return observation;
        }

        initialized_ = true;
        coast_frames_ = 0;
        last_tip_image_ = *initial_tip;
        velocity_px_per_second_ = {};
        last_timestamp_ns_ = frame.timestamp_ns;

        observation.status = automatically_acquired ? PenTrackingState::Acquiring : PenTrackingState::Tracking;
        output_filter_.reset();
        const Point2f filtered_initial = output_filter_.filter(*initial_tip, 1.0 / 60.0);
        observation.tip_image = filtered_initial;
        observation.tip_image_raw = *initial_tip;
        observation.tip_normalized = initial_normalized;
        observation.tip_visible = true;
        observation.confidence = acquisition_confidence;
        observation.template_match_score = automatically_acquired ? 0.0F : 1.0F;
        return observation;
    }

    const double dt_seconds = std::min(0.1, frameDeltaSeconds(frame.timestamp_ns, last_timestamp_ns_));
    Point2f predicted = last_tip_image_;
    if (dt_seconds > 0.0) {
        predicted.x += velocity_px_per_second_.x * static_cast<float>(dt_seconds);
        predicted.y += velocity_px_per_second_.y * static_cast<float>(dt_seconds);
    }

    const MatchResult match = matchTemplateInRoi(gray, template_pixels_, template_width_, template_height_, predicted,
                                                 config_.search_radius);
    if (match.valid && match.score >= config_.min_match_score) {
        if (dt_seconds > 1.0e-4) {
            const float inverse_dt = static_cast<float>(1.0 / dt_seconds);
            const Point2f instantaneous_velocity{(match.center.x - last_tip_image_.x) * inverse_dt,
                                                 (match.center.y - last_tip_image_.y) * inverse_dt};
            const float alpha = std::clamp(config_.velocity_smoothing, 0.0F, 1.0F);
            velocity_px_per_second_.x = alpha * instantaneous_velocity.x + (1.0F - alpha) * velocity_px_per_second_.x;
            velocity_px_per_second_.y = alpha * instantaneous_velocity.y + (1.0F - alpha) * velocity_px_per_second_.y;
        }

        last_tip_image_ = match.center;
        last_timestamp_ns_ = frame.timestamp_ns;
        coast_frames_ = 0;

        Point2f output_center = match.center;
        if (config_.smoothing_enabled) {
            output_center = output_filter_.filter(match.center, dt_seconds > 1.0e-6 ? dt_seconds : 1.0 / 60.0);
        }

        observation.status = PenTrackingState::Tracking;
        observation.tip_image = output_center;
        observation.tip_image_raw = match.center;
        observation.tip_normalized = normalizedFromImage(paper, output_center);
        observation.tip_visible = true;
        observation.confidence = match.score;
        observation.template_match_score = match.score;
        return observation;
    }

    ++coast_frames_;
    if (coast_frames_ <= config_.max_coast_frames) {
        observation.status = PenTrackingState::Coasting;
        observation.tip_image = predicted;
        observation.tip_image_raw = predicted;
        observation.tip_normalized = normalizedFromImage(paper, predicted);
        observation.tip_visible = false;
        observation.confidence = static_cast<float>(
            0.3 * (1.0 - static_cast<double>(coast_frames_) / static_cast<double>(std::max(1, config_.max_coast_frames))));
        observation.template_match_score = match.valid ? match.score : 0.0F;
        return observation;
    }

    observation.status = PenTrackingState::Lost;
    observation.tip_visible = false;
    observation.confidence = 0.0F;
    observation.template_match_score = match.valid ? match.score : 0.0F;
    return observation;
}

}  // namespace drawremake
