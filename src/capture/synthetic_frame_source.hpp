#pragma once

#include <cstdint>
#include <vector>

#include "capture/frame_source.hpp"
#include "core/geometry.hpp"

namespace drawremake {

struct SyntheticSceneSpec {
    int width = 640;
    int height = 480;
    int fps = 60;
    int frame_count = 120;
    Quad paper_corners_normalized{{{0.18F, 0.14F}, {0.84F, 0.10F}, {0.88F, 0.88F}, {0.14F, 0.82F}}};
    Point2f drift_per_frame_normalized{0.0F, 0.0F};
    bool pen_enabled = false;
    Point2f pen_start_normalized{0.32F, 0.32F};
    Point2f pen_end_normalized{0.62F, 0.58F};
    bool pen_contact_enabled = false;
    int pen_hidden_start_frame = 1 << 28;
    int pen_hidden_end_frame = 0;
    int pen_contact_start_frame = 0;
    int pen_contact_end_frame = 1 << 28;
    bool ink_enabled = false;
    bool preexisting_mark_enabled = false;
    bool shadow_enabled = false;
};

class SyntheticFrameSource final : public FrameSource {
public:
    explicit SyntheticFrameSource(SyntheticSceneSpec spec);

    [[nodiscard]] std::optional<FramePacket> next() override;

private:
    SyntheticSceneSpec spec_;
    std::uint64_t next_sequence_ = 0;
    std::vector<unsigned char> ink_texture_;
    int ink_texture_width_ = 0;
    int ink_texture_height_ = 0;
    std::uint64_t last_ink_sequence_ = 0;
    bool has_last_ink_sequence_ = false;
};

}  // namespace drawremake
