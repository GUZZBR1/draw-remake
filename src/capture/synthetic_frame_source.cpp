#include "capture/synthetic_frame_source.hpp"

#include <opencv2/imgproc.hpp>
#include <vector>

#include "capture/opencv_frame_adapter.hpp"

namespace drawremake {
namespace {

cv::Point2f paperNormalizedToImage(const SyntheticSceneSpec& spec, std::uint64_t sequence, const Point2f& position) {
    const float drift_x = spec.drift_per_frame_normalized.x * static_cast<float>(sequence);
    const float drift_y = spec.drift_per_frame_normalized.y * static_cast<float>(sequence);

    std::vector<cv::Point2f> source = {{0.0F, 0.0F}, {1.0F, 0.0F}, {1.0F, 1.0F}, {0.0F, 1.0F}};
    std::vector<cv::Point2f> destination;
    destination.reserve(4);
    for (const auto& normalized : spec.paper_corners_normalized) {
        destination.emplace_back((normalized.x + drift_x) * static_cast<float>(spec.width - 1),
                                 (normalized.y + drift_y) * static_cast<float>(spec.height - 1));
    }

    const cv::Mat normalized_to_image = cv::getPerspectiveTransform(source, destination);
    std::vector<cv::Point2f> input = {{position.x, position.y}};
    std::vector<cv::Point2f> output;
    cv::perspectiveTransform(input, output, normalized_to_image);
    return output.front();
}

Point2f penPositionAt(const SyntheticSceneSpec& spec, std::uint64_t sequence) {
    const float denominator = static_cast<float>(spec.frame_count > 1 ? spec.frame_count - 1 : 1);
    const float t = static_cast<float>(sequence) / denominator;
    return {spec.pen_start_normalized.x + t * (spec.pen_end_normalized.x - spec.pen_start_normalized.x),
            spec.pen_start_normalized.y + t * (spec.pen_end_normalized.y - spec.pen_start_normalized.y)};
}


bool penHidden(const SyntheticSceneSpec& spec, std::uint64_t sequence) {
    return sequence >= static_cast<std::uint64_t>(std::max(0, spec.pen_hidden_start_frame)) &&
           sequence < static_cast<std::uint64_t>(std::max(0, spec.pen_hidden_end_frame));
}

bool contactActive(const SyntheticSceneSpec& spec, std::uint64_t sequence) {
    return spec.pen_contact_enabled && sequence >= static_cast<std::uint64_t>(std::max(0, spec.pen_contact_start_frame)) &&
           sequence < static_cast<std::uint64_t>(std::max(0, spec.pen_contact_end_frame));
}

cv::Mat paperTextureToImageTransform(const SyntheticSceneSpec& spec, std::uint64_t sequence, const int texture_width,
                                     const int texture_height) {
    const float drift_x = spec.drift_per_frame_normalized.x * static_cast<float>(sequence);
    const float drift_y = spec.drift_per_frame_normalized.y * static_cast<float>(sequence);
    std::vector<cv::Point2f> source = {{0.0F, 0.0F},
                                       {static_cast<float>(texture_width - 1), 0.0F},
                                       {static_cast<float>(texture_width - 1), static_cast<float>(texture_height - 1)},
                                       {0.0F, static_cast<float>(texture_height - 1)}};
    std::vector<cv::Point2f> destination;
    destination.reserve(4);
    for (const auto& normalized : spec.paper_corners_normalized) {
        destination.emplace_back((normalized.x + drift_x) * static_cast<float>(spec.width - 1),
                                 (normalized.y + drift_y) * static_cast<float>(spec.height - 1));
    }
    return cv::getPerspectiveTransform(source, destination);
}

void appendSyntheticInkSegment(std::vector<unsigned char>& texture_pixels, const int texture_width,
                               const int texture_height, const SyntheticSceneSpec& spec, std::uint64_t sequence) {
    cv::Mat texture(texture_height, texture_width, CV_8UC1, texture_pixels.data());
    const float tx = static_cast<float>(texture.cols - 1);
    const float ty = static_cast<float>(texture.rows - 1);
    const Point2f current = penPositionAt(spec, sequence);
    const cv::Point2f to(current.x * tx, current.y * ty);
    if (sequence == 0) {
        cv::circle(texture, to, 1, cv::Scalar(255), cv::FILLED, cv::LINE_AA);
        return;
    }
    const Point2f previous = penPositionAt(spec, sequence - 1);
    const cv::Point2f from(previous.x * tx, previous.y * ty);
    cv::line(texture, from, to, cv::Scalar(255), 3, cv::LINE_AA);
}

void renderSyntheticInkTexture(cv::Mat& image, const std::vector<unsigned char>& texture_pixels, const int texture_width,
                               const int texture_height, const SyntheticSceneSpec& spec, std::uint64_t sequence) {
    if (texture_pixels.empty()) {
        return;
    }
    const cv::Mat texture(texture_height, texture_width, CV_8UC1, const_cast<unsigned char*>(texture_pixels.data()));
    const cv::Mat transform = paperTextureToImageTransform(spec, sequence, texture_width, texture_height);
    cv::Mat warped;
    cv::warpPerspective(texture, warped, transform, image.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, 0);
    cv::Mat mask;
    cv::threshold(warped, mask, 20.0, 255.0, cv::THRESH_BINARY);
    image.setTo(cv::Scalar(28, 28, 32), mask);
}

void drawSyntheticPen(cv::Mat& image, const SyntheticSceneSpec& spec, std::uint64_t sequence) {
    if (spec.shadow_enabled) {
        const cv::Point2f contact_tip = paperNormalizedToImage(spec, sequence, penPositionAt(spec, sequence));
        const cv::Point2f shadow_direction(0.864F, 0.504F);
        const float separation = contactActive(spec, sequence) ? 4.0F : 28.0F;
        const cv::Point2f shadow_tip = contact_tip + shadow_direction * separation;
        const cv::Point2f shadow_tail = shadow_tip + shadow_direction * 62.0F;
        cv::line(image, shadow_tail, shadow_tip, cv::Scalar(112, 112, 116), 10, cv::LINE_AA);
    }
    const cv::Point2f tip = paperNormalizedToImage(spec, sequence, penPositionAt(spec, sequence));
    const cv::Point2f tail(tip.x + 43.0F, tip.y - 64.0F);
    cv::line(image, tail, tip, cv::Scalar(118, 42, 28), 8, cv::LINE_AA);
    cv::line(image, tail, tip, cv::Scalar(170, 75, 45), 3, cv::LINE_AA);
    cv::circle(image, tip, 3, cv::Scalar(18, 18, 18), cv::FILLED, cv::LINE_AA);
}

}  // namespace

SyntheticFrameSource::SyntheticFrameSource(SyntheticSceneSpec spec) : spec_(spec) {
    if (spec_.ink_enabled) {
        ink_texture_width_ = 420;
        ink_texture_height_ = 594;
        ink_texture_.assign(static_cast<std::size_t>(ink_texture_width_) * static_cast<std::size_t>(ink_texture_height_), 0);
    }
}

std::optional<FramePacket> SyntheticFrameSource::next() {
    if (next_sequence_ >= static_cast<std::uint64_t>(spec_.frame_count) || spec_.width <= 0 || spec_.height <= 0 ||
        spec_.fps <= 0) {
        return std::nullopt;
    }

    cv::Mat image(spec_.height, spec_.width, CV_8UC3);
    for (int y = 0; y < image.rows; ++y) {
        const auto shade = static_cast<unsigned char>(52 + (20 * y) / std::max(1, image.rows - 1));
        for (int x = 0; x < image.cols; ++x) {
            image.at<cv::Vec3b>(y, x) = cv::Vec3b(shade, static_cast<unsigned char>(shade + 4),
                                                  static_cast<unsigned char>(shade + 9));
        }
    }

    std::vector<cv::Point> polygon;
    polygon.reserve(4);
    const float drift_x = spec_.drift_per_frame_normalized.x * static_cast<float>(next_sequence_);
    const float drift_y = spec_.drift_per_frame_normalized.y * static_cast<float>(next_sequence_);
    for (const auto& normalized : spec_.paper_corners_normalized) {
        const float x = (normalized.x + drift_x) * static_cast<float>(spec_.width - 1);
        const float y = (normalized.y + drift_y) * static_cast<float>(spec_.height - 1);
        polygon.emplace_back(static_cast<int>(std::lround(x)), static_cast<int>(std::lround(y)));
    }

    cv::fillConvexPoly(image, polygon, cv::Scalar(238, 241, 244), cv::LINE_AA);
    cv::polylines(image, polygon, true, cv::Scalar(80, 90, 100), 2, cv::LINE_AA);
    if (spec_.preexisting_mark_enabled) {
        const cv::Point2f from = paperNormalizedToImage(spec_, next_sequence_, spec_.pen_start_normalized);
        const cv::Point2f to = paperNormalizedToImage(spec_, next_sequence_, spec_.pen_end_normalized);
        cv::line(image, from, to, cv::Scalar(28, 28, 32), 2, cv::LINE_AA);
    }
    if (spec_.pen_enabled) {
        if (spec_.ink_enabled) {
            if (contactActive(spec_, next_sequence_)) {
                if (!has_last_ink_sequence_ || last_ink_sequence_ + 1U == next_sequence_) {
                    appendSyntheticInkSegment(ink_texture_, ink_texture_width_, ink_texture_height_, spec_, next_sequence_);
                } else {
                    cv::Mat texture(ink_texture_height_, ink_texture_width_, CV_8UC1, ink_texture_.data());
                    const Point2f current = penPositionAt(spec_, next_sequence_);
                    cv::circle(texture,
                               cv::Point2f(current.x * static_cast<float>(ink_texture_width_ - 1),
                                           current.y * static_cast<float>(ink_texture_height_ - 1)),
                               1, cv::Scalar(255), cv::FILLED, cv::LINE_AA);
                }
                last_ink_sequence_ = next_sequence_;
                has_last_ink_sequence_ = true;
            }
            renderSyntheticInkTexture(image, ink_texture_, ink_texture_width_, ink_texture_height_, spec_, next_sequence_);
        }
        if (!penHidden(spec_, next_sequence_)) {
            drawSyntheticPen(image, spec_, next_sequence_);
        }
    }

    const auto frame_index = static_cast<unsigned long long>(next_sequence_);
    const auto fps = static_cast<unsigned long long>(spec_.fps);
    const TimestampNs timestamp_ns = static_cast<TimestampNs>((frame_index * 1'000'000'000ULL) / fps);
    auto packet = capture_detail::framePacketFromMat(next_sequence_, timestamp_ns, image);
    ++next_sequence_;
    return packet;
}

}  // namespace drawremake
