#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include "core/frame.hpp"
#include "paper/paper_tracker.hpp"
#include "tracking/pen_tracker.hpp"

namespace drawremake {

struct NormalizedRect {
    float x1 = 0.0F;
    float y1 = 0.0F;
    float x2 = 0.0F;
    float y2 = 0.0F;

    [[nodiscard]] bool isValid() const {
        return x2 > x1 && y2 > y1;
    }
};

enum class PageActionState {
    Initializing,
    Idle,
    Active,
    Settling,
    PageMoved,
};

std::string_view toString(PageActionState state);

enum class PageDiffEventKind {
    NewInk,
    ErasedOrCrossed,
    PageReplaced,
};

std::string_view toString(PageDiffEventKind kind);

struct PageCrop {
    int width = 0;
    int height = 0;
    PixelFormat format = PixelFormat::Bgr8;
    std::vector<std::byte> pixels;

    [[nodiscard]] bool isValid() const {
        return width > 0 && height > 0 &&
               pixels.size() == static_cast<std::size_t>(width) * static_cast<std::size_t>(height) *
                                    static_cast<std::size_t>(bytesPerPixel(format));
    }
};

struct PageDiffEvent {
    std::uint64_t event_id = 0;
    std::uint64_t sequence = 0;
    TimestampNs timestamp_ns = 0;
    PageDiffEventKind kind = PageDiffEventKind::NewInk;
    NormalizedRect bbox_normalized{};
    float changed_area_fraction = 0.0F;
    float confidence = 0.0F;
    PageCrop after_crop;
    PageCrop before_crop;
};

struct PageDiffUpdate {
    PageActionState state = PageActionState::Initializing;
    std::uint64_t sequence = 0;
    TimestampNs timestamp_ns = 0;
    float motion_fraction = 0.0F;
    float pending_diff_fraction = 0.0F;
    std::vector<PageDiffEvent> events;
};

struct PageDiffConfig {
    int rectified_width = 640;
    int rectified_height = 904;
    int tile_cols = 8;
    int tile_rows = 12;
    int init_stable_frames = 3;
    int settle_frames = 6;
    int illumination_blur_kernel = 31;
    float motion_pixel_threshold = 18.0F;
    float motion_area_threshold = 0.002F;
    float tile_motion_area_threshold = 0.015F;
    float ink_dark_threshold = 18.0F;
    float erase_light_threshold = 18.0F;
    int min_component_pixels = 25;
    int merge_dilation_px = 14;
    float crop_padding_fraction = 0.12F;
    int min_crop_padding_px = 16;
    float page_replaced_area_threshold = 0.25F;
    bool include_crops = true;
};

class PageDiffEngine {
public:
    explicit PageDiffEngine(PageDiffConfig config = {});
    ~PageDiffEngine();

    PageDiffEngine(PageDiffEngine&&) noexcept;
    PageDiffEngine& operator=(PageDiffEngine&&) noexcept;
    PageDiffEngine(const PageDiffEngine&) = delete;
    PageDiffEngine& operator=(const PageDiffEngine&) = delete;

    [[nodiscard]] PageDiffUpdate update(const FramePacket& frame,
                                        const PaperState& paper,
                                        const PenObservation* pen = nullptr);
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

bool savePageCropPng(const PageCrop& crop, std::string_view path);

}  // namespace drawremake
