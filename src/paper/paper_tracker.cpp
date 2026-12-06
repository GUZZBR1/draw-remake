#include "paper/paper_tracker.hpp"

#include <algorithm>
#include <array>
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

// True when a contour essentially traces the frame border. This is the signature of a
// segmentation failure - thresholding a featureless frame yields the whole image - as opposed to a
// real sheet that merely fills the picture: a sheet against the edges still has corners and long
// sides that live strictly inside the border.
//
// Measured on the contour itself rather than on the candidate area on purpose: an area ceiling
// cannot tell "the frame" from "a sheet framed tightly", and rejecting by area used to make the
// common close-up framing produce no homography at all.
// Mean angle each corner has to travel around the quad centre, signed and wrapped to (-pi, pi],
// so a small rotation is measured as a small number instead of jumping by 2*pi at the seam.
double quadRotationBetween(const Quad& from, const Quad& to) {
    Point2f from_centre{0.0F, 0.0F};
    Point2f to_centre{0.0F, 0.0F};
    for (std::size_t index = 0; index < from.size(); ++index) {
        from_centre.x += from[index].x / static_cast<float>(from.size());
        from_centre.y += from[index].y / static_cast<float>(from.size());
        to_centre.x += to[index].x / static_cast<float>(to.size());
        to_centre.y += to[index].y / static_cast<float>(to.size());
    }
    double total = 0.0;
    for (std::size_t index = 0; index < from.size(); ++index) {
        const double from_angle =
            std::atan2(static_cast<double>(from[index].y - from_centre.y), static_cast<double>(from[index].x - from_centre.x));
        const double to_angle =
            std::atan2(static_cast<double>(to[index].y - to_centre.y), static_cast<double>(to[index].x - to_centre.x));
        total += std::remainder(to_angle - from_angle, 2.0 * 3.14159265358979323846);
    }
    return total / static_cast<double>(from.size());
}

// Does the ORIGINAL (unprocessed) image still show a sheet/background transition between the
// mask boundary and the frame edge? The mask is built after a downscale, a blur and a morphological
// CLOSE, and that close bridges a gap of a few pixels - so a sheet that is entirely visible with a
// small margin comes out with a mask that touches the frame edge and is indistinguishable from a
// sheet that really runs off the picture. The original image has no such bias.
//
// `edge` selects which frame boundary to test (0 left, 1 top, 2 right, 3 bottom). Returns true when
// the transition IS present in the original, i.e. the sheet is genuinely inside the frame.
bool originalShowsSheetEdgeNearFrameBorder(const cv::Mat& gray, const int edge, const int band_px) {
    if (gray.empty()) {
        return false;
    }
    const int width = gray.cols;
    const int height = gray.rows;
    const bool horizontal = edge == 0 || edge == 2;
    const int limit = horizontal ? width : height;
    const int span = horizontal ? height : width;
    if (limit <= 2 || span <= 2) {
        return false;
    }
    const int band = std::clamp(band_px, 1, limit);
    // Walk AT MOST `band` pixels in from the boundary and look for the largest jump along a line
    // parallel to that boundary. A real edge gives a big step within the band; a mask artefact
    // (the close bridging an already-clean margin) gives none, because the original really does
    // have a margin there.
    double best_jump = 0.0;
    constexpr int kLines = 12;
    for (int line = 0; line < kLines; ++line) {
        const int offset = std::max(1, span / (kLines + 1)) * (line + 1);
        if (offset >= span) {
            break;
        }
        double previous = -1.0;
        for (int step = 0; step <= band; ++step) {
            int x = 0;
            int y = 0;
            switch (edge) {
                case 0: x = step; y = offset; break;
                case 1: x = offset; y = step; break;
                case 2: x = width - 1 - step; y = offset; break;
                default: x = offset; y = height - 1 - step; break;
            }
            const double value = static_cast<double>(gray.at<unsigned char>(y, x));
            if (previous >= 0.0) {
                best_jump = std::max(best_jump, std::abs(value - previous));
            }
            previous = value;
        }
    }
    return best_jump >= 40.0;
}

bool coincidesWithFrameBorder(const std::vector<cv::Point>& contour,
                              const int width,
                              const int height,
                              const PaperTrackerConfig& config,
                              const cv::Mat& original = cv::Mat()) {
    if (width <= 0 || height <= 0 || contour.size() < 3) {
        return false;
    }
    // Small on purpose: the band only has to be wide enough to catch a contour that literally
    // traces the frame. A wide band would also swallow a real sheet framed close to the edges,
    // which is exactly the framing this criterion exists to keep alive. Inside std::max both
    // operands must share a type (a mixed float/double call returns a reference to a temporary).
    const float margin_px = std::max(0.0F, config.frame_border_margin_px);
    const double margin = std::max(1.0, static_cast<double>(margin_px));
    const double left = margin;
    const double top = margin;
    const double right = static_cast<double>(width - 1) - margin;
    const double bottom = static_cast<double>(height - 1) - margin;


    // Sum how much contour length lies in the narrow band along ANY frame edge, as a fraction of
    // the contour perimeter. A contour that traces the frame itself covers each of the four edges
    // once, so the four contributions add up to ~1.25 of the perimeter (the 0.25 slack is the
    // corners being counted twice: a point in the corner band belongs to two edges). A real sheet
    // is flush with at most three sides - the fourth is strictly inside - so it tops out near
    // 0.98. An earlier version compared this sum against a single fraction, and a sheet filling
    // most of a 1280x720 frame (from (8,8) to (1100,711), all four corners visible) reached ~0.98
    // and was rejected every frame, so no homography was ever produced.
    //
    // Measured separation on 1280x720, band 5 px: three-sided sheet 0.980, four-sided sheet
    // 1.253, frame outline 1.250. The threshold sits between them; the four-sided sheet stays
    // rejected on purpose - indistinguishable from the frame.
    double perimeter = 0.0;
    double border_length = 0.0;
    for (std::size_t index = 0; index < contour.size(); ++index) {
        const cv::Point& a = contour[index];
        const cv::Point& b = contour[(index + 1) % contour.size()];
        const double length = std::hypot(static_cast<double>(b.x - a.x), static_cast<double>(b.y - a.y));
        if (length <= 0.0) {
            continue;
        }
        perimeter += length;
        // Sample the segment rather than only its endpoints: the frame outline is frequently
        // delivered as a handful of long chords, so endpoint-only tests would undercount.
        constexpr int kSegmentSamples = 8;
        double covered = 0.0;
        for (int sample = 0; sample < kSegmentSamples; ++sample) {
            const double t = static_cast<double>(sample) / static_cast<double>(kSegmentSamples - 1);
            const double x = static_cast<double>(a.x) + t * static_cast<double>(b.x - a.x);
            const double y = static_cast<double>(a.y) + t * static_cast<double>(b.y - a.y);
            const bool on_vertical = x <= left || x >= right;
            const bool on_horizontal = y <= top || y >= bottom;
            if (on_vertical || on_horizontal) {
                covered += 1.0 / static_cast<double>(kSegmentSamples);
            }
        }
        border_length += length * covered;
    }

    if (perimeter <= 0.0) {
        return false;
    }

    // A contour that runs off the frame is not a sheet: when the sheet leaves the picture, Otsu's
    // foreground ends at the image boundary, so the contour follows the CROP instead of the
    // physical edge and the estimated corners are fabricated (measured: a 1280x720 frame with only
    // the sheet's right edge in view produced the contour (113,0) (113,269) (449,269) (449,0), and
    // that quad was mapped onto the whole unit square, so every exported address and every crop
    // was computed against a rectangle the camera never saw).
    //
    // Such a contour always exposes at least one vertex sitting exactly on the image boundary - the
    // corners of the visible fragment. A sheet that is merely CLOSE to the frame has all four
    // corners strictly inside (a sheet 6 px from the border still has its corners at x=3, y=3, not
    // at 0). So: reject any quad whose corner lands on the frame edge.
    const double edge_x = static_cast<double>(width - 1);
    const double edge_y = static_cast<double>(height - 1);
    const auto on_frame_edge = [edge_x, edge_y](const cv::Point& point) {
        return point.x <= 0 || point.y <= 0 || static_cast<double>(point.x) >= edge_x ||
               static_cast<double>(point.y) >= edge_y;
    };
    bool touches_frame_edge = false;
    std::array<bool, 4> edge_touched{false, false, false, false};
    for (const cv::Point& point : contour) {
        if (!on_frame_edge(point)) {
            continue;
        }
        touches_frame_edge = true;
        if (point.x <= 0) {
            edge_touched[0] = true;
        }
        if (point.y <= 0) {
            edge_touched[1] = true;
        }
        if (static_cast<double>(point.x) >= static_cast<double>(width - 1)) {
            edge_touched[2] = true;
        }
        if (static_cast<double>(point.y) >= static_cast<double>(height - 1)) {
            edge_touched[3] = true;
        }
    }
    if (touches_frame_edge) {
        if (original.empty()) {
            return true;
        }
        // The mask touches the frame edge. That can be a real crop - or an artefact of the
        // downscale + blur + morphological CLOSE, which bridges a small margin and makes a fully
        // visible sheet look cut. Measured: a 1920x1080 frame with the sheet 6 px from the left
        // border had min 55 along the mid-row after thresholding and 0 after the close, so the
        // sheet was rejected while wholly inside the picture. Confirm on the ORIGINAL image: a
        // real crop leaves no sheet/background transition in the band, a bridged margin does.
        const int original_band = std::max(
            4, static_cast<int>(std::lround(static_cast<double>(config.frame_border_margin_px) /
                                            std::max(1.0e-6, 0.75))));
        for (int edge = 0; edge < 4; ++edge) {
            if (edge_touched[static_cast<std::size_t>(edge)] &&
                originalShowsSheetEdgeNearFrameBorder(original, edge, original_band)) {
                return false;  // the sheet genuinely ends inside the frame: not a crop
            }
        }
        return true;
    }

    return border_length / perimeter >= static_cast<double>(config.frame_border_perimeter_fraction);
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
                                                 double& solidity,
                                                 const std::vector<cv::Point>*& source) {
    source = nullptr;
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
    source = largest;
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

            // Reject contours that trace the frame border: that is a segmentation failure (Otsu
            // on a featureless frame describes the whole image), never a sheet. Deliberately not
            // an area ceiling - a real sheet framed tightly against the edges is large too.
            if (coincidesWithFrameBorder(contour, processing.cols, processing.rows, config, gray)) {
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
        const std::vector<cv::Point>* fallback_source = nullptr;
        double fallback_area = 0.0;
        double fallback_solidity = 0.0;
        best_corners = largestContourRectangle(contours, minimum_area, fallback_area, fallback_solidity, fallback_source);
        // Same criterion as the quad path: the frame itself must never become the sheet.
        if (fallback_source != nullptr &&
            coincidesWithFrameBorder(*fallback_source, processing.cols, processing.rows, config, gray)) {
            best_corners.clear();
        }
        best_area = fallback_area;
        best_solidity = fallback_solidity * 0.8;
        rectangle_fallback = !best_corners.empty();
    }

    if (best_corners.size() != 4) {
        return result;
    }

    std::optional<Quad> scaled_hint;
    if (identity_hint != nullptr) {
        Quad hint = *identity_hint;
        for (auto& corner : hint) {
            corner.x = static_cast<float>(static_cast<double>(corner.x) * scale);
            corner.y = static_cast<float>(static_cast<double>(corner.y) * scale);
        }
        scaled_hint = hint;
    }
    // The hint arrives in ORIGINAL frame coordinates while detection runs on the resized image.
    // Passing it straight through made the sort anchors and the smoothing blend mix two coordinate
    // systems whenever detection_width scaled the frame - the corners were then wrong by the scale
    // factor, which is what silently broke edge tracking on every frame larger than 480 px wide.
    Quad ordered = orderCorners(best_corners, scaled_hint.has_value() ? &*scaled_hint : nullptr);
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
        // Republishing the previous quad verbatim used to mean the published corners froze for
        // the whole detection interval: measured drift reached half the sheet (~212 px on a
        // 440 px sheet turning 10 deg/frame) while the state still reported `locked` with
        // confidence 1.0. Follow the four edges every frame instead - it costs a perimeter walk,
        // not a segmentation - and fall back to the stored quad only when the edges are not
        // confidently visible.
        //
        // Measured before letting the reported pen tip gate this path: forcing full detection while
        // writing made the published geometry WORSE, not better, on a sheet sliding under a stroke
        // (at 4/8/16 px of movement the fast fit was within 1.6-1.8 px while detection - smoothed
        // with temporal_smoothing_alpha, see below - landed 4.1/7.3/13.7 px away). The fast fit is
        // seeded from the previous quad and follows all four edges each frame, so a partially
        // supported side does not persist the way a periodic detection gap would. Leaving the tip
        // out of this branch is therefore deliberate.
        if (previous_homography_.has_value()) {
            const auto followed = trackQuadEdges(frame, previous_corners_, config_.edge_tracking);
            if (followed.has_value()) {
                const Quad refined = orderQuadCorners(followed->corners, &previous_corners_);
                auto homography = Homography::fromPointCorrespondences(refined, normalizedPaperCorners());
                if (homography.has_value()) {
                    tracked_rotation_since_detection_ += quadRotationBetween(previous_corners_, refined);
                    previous_corners_ = refined;
                    previous_homography_ = homography;
                    state.status = PaperStatus::Locked;
                    state.corners_image = refined;
                    state.image_to_normalized = homography;
                    state.confidence = std::min(1.0F, last_detection_confidence_ + 0.05F);
                    return state;
                }
            }
        }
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

    // Hand detection the last geometry the tracker actually observed. previous_corners_ is updated
    // by the edge follower every frame, so it ALREADY follows the sheet's rotation; rotating it
    // again by tracked_rotation_since_detection_ predicted the next frame instead and handed
    // detection a reference one full interval ahead of the sheet. On a square sheet that extra turn
    // is exactly what picks a neighbouring corner, and the wrong permutation then becomes the new
    // reference (measured: a sheet truly at 48 deg produced a hint at 72 deg). The accumulated
    // rotation is only a diagnostic now.
    std::optional<Quad> identity_hint;
    if (has_previous_corners_) {
        identity_hint = previous_corners_;
    }
    const Detection detection = detectPaper(frame, config_, identity_hint.has_value() ? &*identity_hint : nullptr);
    tracked_rotation_since_detection_ = 0.0;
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
