#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace drawremake {

using TimestampNs = std::int64_t;

enum class PixelFormat {
    Gray8,
    Bgr8,
    Rgb8,
};

constexpr int bytesPerPixel(PixelFormat format) {
    switch (format) {
        case PixelFormat::Gray8:
            return 1;
        case PixelFormat::Bgr8:
        case PixelFormat::Rgb8:
            return 3;
    }
    return 0;
}

struct FramePacket {
    std::uint64_t sequence = 0;
    TimestampNs timestamp_ns = 0;
    int width = 0;
    int height = 0;
    int stride_bytes = 0;
    PixelFormat format = PixelFormat::Bgr8;
    std::shared_ptr<const std::vector<std::byte>> storage;

    [[nodiscard]] const std::byte* data() const {
        return storage == nullptr ? nullptr : storage->data();
    }

    [[nodiscard]] bool isValid() const {
        return data() != nullptr && width > 0 && height > 0 &&
               stride_bytes >= width * bytesPerPixel(format) &&
               storage->size() >= static_cast<std::size_t>(stride_bytes) * static_cast<std::size_t>(height);
    }

    static FramePacket fromVector(std::uint64_t sequence,
                                  TimestampNs timestamp_ns,
                                  int width,
                                  int height,
                                  PixelFormat format,
                                  std::vector<std::byte> pixels,
                                  int stride_bytes = 0) {
        if (stride_bytes == 0) {
            stride_bytes = width * bytesPerPixel(format);
        }
        FramePacket frame;
        frame.sequence = sequence;
        frame.timestamp_ns = timestamp_ns;
        frame.width = width;
        frame.height = height;
        frame.stride_bytes = stride_bytes;
        frame.format = format;
        frame.storage = std::make_shared<const std::vector<std::byte>>(std::move(pixels));
        return frame;
    }
};

}  // namespace drawremake
