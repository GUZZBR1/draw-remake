#include "capture/video_file_frame_source.hpp"

#include <opencv2/videoio.hpp>
#include <stdexcept>
#include <utility>

#include "capture/opencv_frame_adapter.hpp"

namespace drawremake {

struct VideoFileFrameSource::Impl {
    explicit Impl(std::string input_path) : path(std::move(input_path)), capture(path) {
        if (!capture.isOpened()) {
            throw std::runtime_error("could not open video file: " + path);
        }
        const double detected_fps = capture.get(cv::CAP_PROP_FPS);
        if (detected_fps > 1.0) {
            fps = detected_fps;
        }
    }

    std::string path;
    cv::VideoCapture capture;
    double fps = 30.0;
    std::uint64_t next_sequence = 0;
};

VideoFileFrameSource::VideoFileFrameSource(std::string path) : impl_(std::make_unique<Impl>(std::move(path))) {}

VideoFileFrameSource::~VideoFileFrameSource() = default;

std::optional<FramePacket> VideoFileFrameSource::next() {
    cv::Mat image;
    if (!impl_->capture.read(image) || image.empty()) {
        return std::nullopt;
    }

    const auto sequence = impl_->next_sequence;
    const auto timestamp_ns = static_cast<TimestampNs>((static_cast<double>(sequence) * 1'000'000'000.0) / impl_->fps);
    ++impl_->next_sequence;
    return capture_detail::framePacketFromMat(sequence, timestamp_ns, image);
}

double VideoFileFrameSource::fps() const {
    return impl_->fps;
}

}  // namespace drawremake
