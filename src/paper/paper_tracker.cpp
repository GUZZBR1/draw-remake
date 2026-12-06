#include "paper/paper_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <utility>
#include <vector>

#include "core/corner_ordering.hpp"
#include "core/frame_view.hpp"

namespace drawremake {
namespace {

struct Detection {
    Quad corners{};
    double area_fraction = 0.0;
    double solidity = 0.0;
    bool rectangle_fallback = false;
};

Quad normalizedPaperCorners() {
    return {{{0.0F, 0.0F}, {1.0F, 0.0F}, {1.0F, 1.0F}, {0.0F, 1.0F}}};
}

// Corner identity is continuous, not heuristic: the previous frame's corners anchor the winding
// so a sheet rotated away from the camera diagonal never silently swaps TL/TR/BR/BL.
Quad orderCorners(const std::vector<cv::Point2f>& input, const Quad* identity_hint) {
    Quad quad{};
    if (input.size() != quad.size()) {
        return quad;
    }
    for (std::size_t i = 0; i < quad.size(); ++i) {
        quad[i] = {input[i].x, input[i].y};
    }
    return orderQuadCorners(quad, identity_hint);
}

float meanCornerDistance(const Quad& a, const Quad& b) {
    float sum = 0.0F;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += std::hypot(a[i].x - b[i].x, a[i].y - b[i].y);
    }
    return sum / static_cast<float>(a.size());
}

std::vector<cv::Point2f> largestContourRectangle(const std::vector<std::vector<cv::Point>>& contours,
                                                 const double minimum_area,
                                                 double& largest_valid_area,
                                                 double& solidity) {
    const std::vector<cv::Point>* largest = nullptr;
    double largest_area = 0.0;
    for (const auto& contour : contours) {
        const double area = cv::contourArea(contour);
        if (area > largest_area) {
            largest_area = area;
            largest = &contour;
        }
    }
    if (largest == nullptr || largest_area < minimum_area) {
        return {};
    }

    const cv::RotatedRect rectangle = cv::minAreaRect(*largest);
    cv::Point2f rectangle_points[4];
    rectangle.points(rectangle_points);

    std::vector<cv::Point2f> points;
    points.reserve(4);
    for (const auto& point : rectangle_points) {
        points.push_back(point);
    }

    std::vector<cv::Point> hull;
    cv::convexHull(*largest, hull);
    const double hull_area = hull.empty() ? largest_area : cv::contourArea(hull);
    solidity = hull_area > 0.0 ? std::clamp(largest_area / hull_area, 0.0, 1.0) : 0.0;
    largest_valid_area = largest_area;
    return points;
}

Detection detectPaper(const FramePacket& frame,
                     const PaperTrackerConfig& config,
                     const Quad* identity_hint) {
    Detection result;
    if (!frame.isValid()) {
        return result;
    }

    const cv::Mat view = frameView(frame);
    cv::Mat gray;
    if (frame.format == PixelFormat::Gray8) {
        gray = view;
    } else if (frame.format == PixelFormat::Bgr8) {
        cv::cvtColor(view, gray, cv::COLOR_BGR2GRAY);
    } else {
        cv::cvtColor(view, gray, cv::COLOR_RGB2GRAY);
    }

    double min_intensity = 0.0;
    double max_intensity = 0.0;
    cv::minMaxLoc(gray, &min_intensity, &max_intensity);
    if (max_intensity - min_intensity < 20.0) {
        return result;
    }

    double scale = 1.0;
    cv::Mat processing = gray;
    if (config.detection_width > 0 && gray.cols > config.detection_width) {
        scale = static_cast<double>(config.detection_width) / static_cast<double>(gray.cols);
        const int resized_height = std::max(1, static_cast<int>(std::lround(static_cast<double>(gray.rows) * scale)));
        cv::resize(gray, processing, cv::Size(config.detection_width, resized_height), 0.0, 0.0, cv::INTER_AREA);
    }

    cv::Mat blurred;
    cv::GaussianBlur(processing, blurred, cv::Size(5, 5), 0.0);
    cv::Mat mask;
    cv::threshold(blurred, mask, 0.0, 255.0, cv::THRESH_BINARY + cv::THRESH_OTSU);

    const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    const double frame_area = static_cast<double>(processing.cols) * static_cast<double>(processing.rows);
    const double minimum_area = frame_area * static_cast<double>(config.min_area_fraction);

    double best_area = 0.0;
    double best_solidity = 0.0;
    std::vector<cv::Point2f> best_corners;

    for (const auto& contour : contours) {
        const double area = cv::contourArea(contour);
        if (area < minimum_area || area <= best_area) {
            continue;
        }

        const double perimeter = cv::arcLength(contour, true);
        if (perimeter <= 0.0) {
            continue;
        }

        for (const double epsilon_fraction : {0.01, 0.02, 0.035, 0.05}) {
            std::vector<cv::Point> approximated;
            cv::approxPolyDP(contour, approximated, perimeter * epsilon_fraction, true);
            if (approximated.size() != 4 || !cv::isContourConvex(approximated)) {
                continue;
            }

            std::vector<cv::Point> hull;
            cv::convexHull(contour, hull);
            const double hull_area = hull.empty() ? area : cv::contourArea(hull);
            const double contour_solidity = hull_area > 0.0 ? std::clamp(area / hull_area, 0.0, 1.0) : 0.0;

            // A full-frame contour is a segmentation failure, not a sheet: on a featureless frame
            // Otsu splits the whole image and `minAreaRect`/`approxPolyDP` happily describe the
            // frame itself. Accepting that as a corner quad is what let a lost tracker keep
            // re-locking onto nothing.
            const double fraction = area / frame_area;
            if (fraction > config.max_area_fraction) {
                continue;
            }

            best_area = area;
            best_solidity = contour_solidity;
            best_corners.clear();
            for (const auto& point : approximated) {
                best_corners.emplace_back(static_cast<float>(point.x), static_cast<float>(point.y));
            }
            break;
        }
    }

    bool rectangle_fallback = false;
    if (best_corners.empty()) {
        double fallback_area = 0.0;
        double fallback_solidity = 0.0;
        best_corners = largestContourRectangle(contours, minimum_area, fallback_area, fallback_solidity);
        // Same rejection for the rotated-rectangle path: never let the frame itself become the sheet.
        if (fallback_area / frame_area > config.max_area_fraction) {
            best_corners.clear();
        }
        best_area = fallback_area;
        best_solidity = fallback_solidity * 0.8;
        rectangle_fallback = !best_corners.empty();
    }

    if (best_corners.size() != 4) {
        return result;
    }

    Quad ordered = orderCorners(best_corners, identity_hint);
    const double inverse_scale = 1.0 / scale;
    for (auto& corner : ordered) {
        corner.x = static_cast<float>(static_cast<double>(corner.x) * inverse_scale);
        corner.y = static_cast<float>(static_cast<double>(corner.y) * inverse_scale);
    }

    result.corners = ordered;
    result.area_fraction = best_area / frame_area;
    result.solidity = best_solidity;
    result.rectangle_fallback = rectangle_fallback;
    return result;
}

float detectionConfidence(const Detection& detection) {
    if (detection.area_fraction <= 0.0) {
        return 0.0F;
    }
    const double area_score = std::clamp(detection.area_fraction / 0.45, 0.0, 1.0);
    const double solidity_score = std::clamp((detection.solidity - 0.70) / 0.30, 0.0, 1.0);
    double confidence = 0.30 + 0.40 * area_score + 0.25 * solidity_score + 0.05;
    if (detection.rectangle_fallback) {
        confidence -= 0.20;
    }
    return static_cast<float>(std::clamp(confidence, 0.0, 1.0));
}

}  // namespace

std::string_view toString(PaperStatus status) {
    switch (status) {
        case PaperStatus::Lost:
            return "lost";
        case PaperStatus::Detecting:
            return "detecting";
        case PaperStatus::Locked:
            return "locked";
        case PaperStatus::Degraded:
            return "degraded";
    }
    return "unknown";
}

PaperState PaperTracker::updateCalibrated(const FramePacket& frame) {
    PaperState state;
    state.sequence = frame.sequence;
    state.timestamp_ns = frame.timestamp_ns;
    if (!frame.isValid()) {
        return state;
    }
    if (!has_previous_corners_) {
        Quad calibrated = *config_.calibrated_corners_normalized;
        for (auto& corner : calibrated) {
            corner.x *= static_cast<float>(frame.width - 1);
            corner.y *= static_cast<float>(frame.height - 1);
        }
        previous_corners_ = orderQuadCorners(calibrated, nullptr);
        has_previous_corners_ = true;
    }

    const auto fit = trackQuadEdges(frame, previous_corners_, config_.edge_tracking);
    if (fit.has_value()) {
        // Edge lines are unlabelled, so an intersection can come back reordered. Re-anchor every
        // refined quad to the calibrated orientation instead of trusting the tracker's order.
        const Quad refined = orderQuadCorners(fit->corners, &previous_corners_);
        auto homography = Homography::fromPointCorrespondences(refined, normalizedPaperCorners());
        if (homography.has_value()) {
            previous_corners_ = refined;
            previous_homography_ = homography;
            missed_frames_ = 0;
            state.corners_image = refined;
            state.image_to_normalized = homography;
            state.confidence = fit->support;
            state.status = PaperStatus::Locked;
            return state;
        }
    }

    // The last verified quad stays as the search seed, but is only published for a short coast.
    if (previous_homography_.has_value() && missed_frames_ < config_.max_coast_frames) {
        ++missed_frames_;
        state.status = PaperStatus::Degraded;
        state.corners_image = previous_corners_;
        state.confidence = static_cast<float>(
            0.5 * (1.0 - static_cast<double>(missed_frames_) / static_cast<double>(std::max(1, config_.max_coast_frames))));
        return state;
    }
    previous_homography_.reset();
    return state;
}

PaperState PaperTracker::update(const FramePacket& frame) {
    if (config_.calibrated_corners_normalized.has_value()) {
        return updateCalibrated(frame);
    }
    PaperState state;
    state.sequence = frame.sequence;
    state.timestamp_ns = frame.timestamp_ns;

    if (config_.fixed_corners_normalized.has_value() && frame.isValid()) {
        Quad corners = *config_.fixed_corners_normalized;
        for (auto& corner : corners) {
            corner.x *= static_cast<float>(frame.width - 1);
            corner.y *= static_cast<float>(frame.height - 1);
        }
        // Fixed corners are hand-entered; normalise their winding before trusting them.
        if (quadSignedArea(corners) < 0.0) {
            corners = orderQuadCorners(corners, nullptr);
        }
        auto homography = Homography::fromPointCorrespondences(corners, normalizedPaperCorners());
        if (homography.has_value()) {
            state.corners_image = corners;
            state.image_to_normalized = homography;
            state.confidence = 1.0F;
            state.status = PaperStatus::Locked;
            return state;
        }
    }

    // A confident locked quad is republished without re-running Otsu + morphology + contours on
    // every frame: detection is only scheduled periodically, or when something is actually
    // writing on the sheet (the quad then has to keep up with the hand).
    ++frames_since_detection_;
    const bool periodic_due = frames_since_detection_ >= std::max(1, config_.detection_interval_frames);
    // The republish path may only SKIP work that would confirm a sheet that is already trusted.
    // Three conditions are load-bearing:
    //  - the lock is already established (consecutive_detections_ >= required): otherwise a single
    //    good frame would be republished as "locked" and the warm-up contract, and the golden
    //    "detecting, detecting, locked..." sequence, would be skipped;
    //  - missed_frames_ == 0: once a detection has failed the sheet is degraded and must be coasted
    //    (and eventually lost), not served as Locked off a stale confidence;
    //  - previous_homography_: the address is dropped when the sheet is gone, so there is nothing
    //    to republish. Without the last two a tracker that lost the sheet re-locked onto nothing
    //    every detection_interval_frames and never reached Lost.
    const bool already_locked =
        consecutive_detections_ >= std::max(1, config_.consecutive_detections_required);
    const bool high_confidence = already_locked && has_last_detection_confidence_ &&
                                 last_detection_confidence_ >= 0.90F && missed_frames_ == 0 &&
                                 previous_homography_.has_value();
    if (high_confidence && !periodic_due) {
        const bool stroke_in_progress =
            pen_tip_normalized_.has_value() && pen_tip_normalized_->x >= -0.1F && pen_tip_normalized_->x <= 1.1F &&
            pen_tip_normalized_->y >= -0.1F && pen_tip_normalized_->y <= 1.1F;
        if (!stroke_in_progress) {
            state.status = PaperStatus::Locked;
            state.corners_image = previous_corners_;
            state.image_to_normalized = previous_homography_;
            state.confidence = std::min(1.0F, last_detection_confidence_ + 0.05F);
            return state;
        }
    }

    const Detection detection = detectPaper(frame, config_, has_previous_corners_ ? &previous_corners_ : nullptr);
    frames_since_detection_ = 0;
    if (detection.area_fraction > 0.0) {
        Quad corners = detection.corners;
        if (has_previous_corners_ &&
            meanCornerDistance(corners, previous_corners_) <= config_.max_smoothing_jump_px) {
            const float alpha = std::clamp(config_.temporal_smoothing_alpha, 0.0F, 1.0F);
            for (std::size_t i = 0; i < corners.size(); ++i) {
                corners[i].x = alpha * corners[i].x + (1.0F - alpha) * previous_corners_[i].x;
                corners[i].y = alpha * corners[i].y + (1.0F - alpha) * previous_corners_[i].y;
            }
        }

        auto homography = Homography::fromPointCorrespondences(corners, normalizedPaperCorners());
        if (homography.has_value()) {
            ++consecutive_detections_;
            missed_frames_ = 0;
            previous_corners_ = corners;
            previous_homography_ = homography;
            has_previous_corners_ = true;

            state.corners_image = corners;
            state.image_to_normalized = homography;
            const float detection_confidence = detectionConfidence(detection);
            last_detection_confidence_ = detection_confidence;
            has_last_detection_confidence_ = true;
            state.confidence = detection_confidence;
            state.status = consecutive_detections_ >= config_.consecutive_detections_required ? PaperStatus::Locked
                                                                                             : PaperStatus::Detecting;
            if (state.status == PaperStatus::Locked) {
                state.confidence = std::min(1.0F, state.confidence + 0.05F);
            }
            return state;
        }
    }

    consecutive_detections_ = 0;
    if (has_previous_corners_ && previous_homography_.has_value() && missed_frames_ < config_.max_coast_frames) {
        ++missed_frames_;
        state.status = PaperStatus::Degraded;
        state.corners_image = previous_corners_;
        const double remaining = 1.0 - static_cast<double>(missed_frames_) /
                                            static_cast<double>(std::max(1, config_.max_coast_frames));
        state.confidence = static_cast<float>(0.5 * std::clamp(remaining, 0.0, 1.0));
        return state;
    }

    has_previous_corners_ = false;
    previous_homography_.reset();
    missed_frames_ = 0;
    has_last_detection_confidence_ = false;
    last_detection_confidence_ = 0.0F;
    consecutive_detections_ = 0;
    state.status = PaperStatus::Lost;
    state.confidence = 0.0F;
    return state;
}

}  // namespace drawremake
