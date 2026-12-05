#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

#include "core/frame.hpp"
#include "core/geometry.hpp"
#include "core/homography.hpp"

namespace drawremake {

enum class PaperStatus {
    Lost,
    Detecting,
    Locked,
    Degraded,
};

std::string_view toString(PaperStatus status);

struct PaperState {
    PaperStatus status = PaperStatus::Lost;
    std::uint64_t sequence = 0;
    TimestampNs timestamp_ns = 0;
    Quad corners_image{};
    std::optional<Homography> image_to_normalized;
    float confidence = 0.0F;
};

class PaperTracker {
public:
    PaperTracker() = default;

    [[nodiscard]] PaperState update(const FramePacket& frame);

private:
    Quad previous_corners_{};
    bool has_previous_corners_ = false;
};

}  // namespace drawremake
