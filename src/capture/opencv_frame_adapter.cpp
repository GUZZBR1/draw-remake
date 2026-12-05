#include "capture/opencv_frame_adapter.hpp"

#include <cstring>
#include <stdexcept>

namespace drawremake::capture_detail {

FramePacket framePacketFromMat(std::uint64_t sequence, TimestampNs timestamp_ns, const cv::Mat& image) {
    if (image.empty()) {
        return {};
    }

    PixelFormat format;
    int channels = 0;
    if (image.type() == CV_8UC3) {
        format = PixelFormat::Bgr8;
        channels = 3;
    } else if (image.type() == CV_8UC1) {
        format = PixelFormat::Gray8;
        channels = 1;
    } else {
        throw std::runtime_error("unsupported OpenCV image type for FramePacket conversion");
    }

    const int row_bytes = image.cols * channels;
    std::vector<std::byte> pixels(static_cast<std::size_t>(row_bytes) * static_cast<std::size_t>(image.rows));
    for (int row = 0; row < image.rows; ++row) {
        const auto* source = image.ptr<unsigned char>(row);
        auto* destination = reinterpret_cast<unsigned char*>(pixels.data()) +
                            static_cast<std::size_t>(row) * static_cast<std::size_t>(row_bytes);
        std::memcpy(destination, source, static_cast<std::size_t>(row_bytes));
    }

    return FramePacket::fromVector(sequence, timestamp_ns, image.cols, image.rows, format, std::move(pixels), row_bytes);
}

}  // namespace drawremake::capture_detail
