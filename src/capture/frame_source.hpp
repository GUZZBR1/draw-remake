#pragma once

#include <optional>

#include "core/frame.hpp"

namespace drawremake {

class FrameSource {
public:
    virtual ~FrameSource() = default;

    [[nodiscard]] virtual std::optional<FramePacket> next() = 0;
};

}  // namespace drawremake
