#pragma once

#include <opencv2/core/mat.hpp>

#include "core/frame.hpp"

namespace drawremake::capture_detail {

FramePacket framePacketFromMat(std::uint64_t sequence, TimestampNs timestamp_ns, const cv::Mat& image);

}  // namespace drawremake::capture_detail
