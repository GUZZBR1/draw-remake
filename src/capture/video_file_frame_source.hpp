#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "capture/frame_source.hpp"

namespace drawremake {

class VideoFileFrameSource final : public FrameSource {
public:
    explicit VideoFileFrameSource(std::string path);
    ~VideoFileFrameSource() override;

    VideoFileFrameSource(const VideoFileFrameSource&) = delete;
    VideoFileFrameSource& operator=(const VideoFileFrameSource&) = delete;

    [[nodiscard]] std::optional<FramePacket> next() override;
    [[nodiscard]] double fps() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace drawremake
