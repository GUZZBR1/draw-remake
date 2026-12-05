#include "capture/synthetic_frame_source.hpp"

#include <opencv2/imgproc.hpp>
#include <vector>

#include "capture/opencv_frame_adapter.hpp"

namespace drawremake {

SyntheticFrameSource::SyntheticFrameSource(SyntheticSceneSpec spec) : spec_(spec) {}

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

    const auto frame_index = static_cast<unsigned long long>(next_sequence_);
    const auto fps = static_cast<unsigned long long>(spec_.fps);
    const TimestampNs timestamp_ns = static_cast<TimestampNs>((frame_index * 1'000'000'000ULL) / fps);
    auto packet = capture_detail::framePacketFromMat(next_sequence_, timestamp_ns, image);
    ++next_sequence_;
    return packet;
}

}  // namespace drawremake
