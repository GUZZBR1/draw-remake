#include "paper/page_diff_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace drawremake {
namespace {

cv::Mat frameToBgrView(const FramePacket& frame) {
    const int cv_type = frame.format == PixelFormat::Gray8 ? CV_8UC1 : CV_8UC3;
    cv::Mat raw(frame.height,
                frame.width,
                cv_type,
                const_cast<std::byte*>(frame.data()),
                static_cast<std::size_t>(frame.stride_bytes));
    if (frame.format == PixelFormat::Bgr8) {
        return raw;
    }
    cv::Mat bgr;
    if (frame.format == PixelFormat::Gray8) {
        cv::cvtColor(raw, bgr, cv::COLOR_GRAY2BGR);
    } else {
        cv::cvtColor(raw, bgr, cv::COLOR_RGB2BGR);
    }
    return bgr;
}

cv::Matx33d homographyToRectifiedMatrix(const Homography& image_to_normalized, int width, int height) {
    const auto& m = image_to_normalized.matrix();
    const double sx = static_cast<double>(width);
    const double sy = static_cast<double>(height);
    return cv::Matx33d(m[0] * sx, m[1] * sx, m[2] * sx,
                       m[3] * sy, m[4] * sy, m[5] * sy,
                       m[6], m[7], m[8]);
}

cv::Mat normalizeIllumination(const cv::Mat& gray, int blur_kernel) {
    int ksize = std::max(3, blur_kernel);
    if (ksize % 2 == 0) {
        ++ksize;
    }
    // Estimate local paper-white envelope via morphological dilation + smoothing so
    // dark ink strokes do not pull the background down and create bright halos.
    const cv::Mat morph_kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(ksize, ksize));
    cv::Mat dilated;
    cv::dilate(gray, dilated, morph_kernel);
    cv::Mat bg;
    cv::GaussianBlur(dilated, bg, cv::Size(ksize, ksize), 0.0, 0.0, cv::BORDER_REPLICATE);

    cv::Mat gray_f;
    cv::Mat bg_f;
    gray.convertTo(gray_f, CV_32FC1);
    bg.convertTo(bg_f, CV_32FC1);

    cv::Mat ratio = (gray_f + 1.0F) / (bg_f + 1.0F);
    cv::Mat normalized;
    ratio.convertTo(normalized, CV_8UC1, 220.0);
    return normalized;
}

PageCrop extractCrop(const cv::Mat& bgr, const cv::Rect& rect) {
    PageCrop crop;
    const cv::Rect bounded = rect & cv::Rect(0, 0, bgr.cols, bgr.rows);
    if (bounded.width <= 0 || bounded.height <= 0) {
        return crop;
    }
    cv::Mat sub = bgr(bounded).clone();
    crop.width = sub.cols;
    crop.height = sub.rows;
    crop.format = PixelFormat::Bgr8;
    const std::size_t byte_count =
        static_cast<std::size_t>(sub.cols) * static_cast<std::size_t>(sub.rows) * 3U;
    crop.pixels.resize(byte_count);
    std::memcpy(crop.pixels.data(), sub.data, byte_count);
    return crop;
}

cv::Rect expandRectWithPadding(const cv::Rect& rect,
                               int page_width,
                               int page_height,
                               float padding_fraction,
                               int min_padding_px) {
    const int pad_x = std::max(
        min_padding_px, static_cast<int>(std::lround(static_cast<float>(rect.width) * padding_fraction)));
    const int pad_y = std::max(
        min_padding_px, static_cast<int>(std::lround(static_cast<float>(rect.height) * padding_fraction)));
    const int x1 = std::max(0, rect.x - pad_x);
    const int y1 = std::max(0, rect.y - pad_y);
    const int x2 = std::min(page_width, rect.x + rect.width + pad_x);
    const int y2 = std::min(page_height, rect.y + rect.height + pad_y);
    return cv::Rect(x1, y1, std::max(0, x2 - x1), std::max(0, y2 - y1));
}

}  // namespace

std::string_view toString(PageActionState state) {
    switch (state) {
        case PageActionState::Initializing:
            return "initializing";
        case PageActionState::Idle:
            return "idle";
        case PageActionState::Active:
            return "active";
        case PageActionState::Settling:
            return "settling";
        case PageActionState::PageMoved:
            return "page_moved";
    }
    return "initializing";
}

std::string_view toString(PageDiffEventKind kind) {
    switch (kind) {
        case PageDiffEventKind::NewInk:
            return "new_ink";
        case PageDiffEventKind::ErasedOrCrossed:
            return "erased_or_crossed";
        case PageDiffEventKind::PageReplaced:
            return "page_replaced";
    }
    return "new_ink";
}

struct PageDiffEngine::Impl {
    PageDiffConfig config;
    bool has_clean_page = false;
    int init_stable_count = 0;
    std::vector<int> tile_settle_counts;
    std::uint64_t next_event_id = 1;

    cv::Mat clean_page_bgr;
    cv::Mat clean_page_norm;
    cv::Mat prev_norm;

    explicit Impl(PageDiffConfig cfg) : config(cfg) {}

    void resetTileCounts() {
        const int cols = std::max(1, config.tile_cols);
        const int rows = std::max(1, config.tile_rows);
        tile_settle_counts.assign(static_cast<std::size_t>(cols * rows), 0);
    }

    void reset() {
        has_clean_page = false;
        init_stable_count = 0;
        tile_settle_counts.clear();
        clean_page_bgr.release();
        clean_page_norm.release();
        prev_norm.release();
    }
};

PageDiffEngine::PageDiffEngine(PageDiffConfig config)
    : impl_(std::make_unique<Impl>(config)) {}

PageDiffEngine::~PageDiffEngine() = default;
PageDiffEngine::PageDiffEngine(PageDiffEngine&&) noexcept = default;
PageDiffEngine& PageDiffEngine::operator=(PageDiffEngine&&) noexcept = default;

void PageDiffEngine::reset() {
    impl_->reset();
}

PageDiffUpdate PageDiffEngine::update(const FramePacket& frame,
                                      const PaperState& paper,
                                      const PenObservation* pen) {
    PageDiffUpdate result;
    result.sequence = frame.sequence;
    result.timestamp_ns = frame.timestamp_ns;

    if (!frame.isValid() || paper.status != PaperStatus::Locked || !paper.image_to_normalized.has_value()) {
        impl_->resetTileCounts();
        impl_->init_stable_count = 0;
        impl_->prev_norm.release();
        result.state = PageActionState::PageMoved;
        return result;
    }

    const int width = std::max(32, impl_->config.rectified_width);
    const int height = std::max(32, impl_->config.rectified_height);
    const double total_pixels = static_cast<double>(width) * static_cast<double>(height);

    const cv::Mat src_bgr = frameToBgrView(frame);
    const cv::Matx33d warp_matrix = homographyToRectifiedMatrix(*paper.image_to_normalized, width, height);

    cv::Mat rectified_bgr;
    cv::warpPerspective(src_bgr,
                        rectified_bgr,
                        warp_matrix,
                        cv::Size(width, height),
                        cv::INTER_LINEAR,
                        cv::BORDER_REPLICATE);

    cv::Mat gray;
    cv::cvtColor(rectified_bgr, gray, cv::COLOR_BGR2GRAY);
    const cv::Mat norm_gray = normalizeIllumination(gray, impl_->config.illumination_blur_kernel);

    cv::Mat motion_norm;
    cv::GaussianBlur(norm_gray, motion_norm, cv::Size(3, 3), 0.0, 0.0, cv::BORDER_REPLICATE);

    cv::Mat motion_mask = cv::Mat::zeros(height, width, CV_8UC1);
    float motion_fraction = 0.0F;
    if (!impl_->prev_norm.empty() && impl_->prev_norm.size() == motion_norm.size()) {
        cv::Mat frame_diff;
        cv::absdiff(motion_norm, impl_->prev_norm, frame_diff);
        motion_mask = frame_diff >= static_cast<unsigned char>(
                                        std::clamp(impl_->config.motion_pixel_threshold, 1.0F, 255.0F));
        motion_fraction = static_cast<float>(cv::countNonZero(motion_mask) / total_pixels);
    }
    impl_->prev_norm = motion_norm.clone();
    result.motion_fraction = motion_fraction;

    const bool has_global_motion = motion_fraction >= impl_->config.motion_area_threshold;

    if (!impl_->has_clean_page) {
        if (!has_global_motion) {
            ++impl_->init_stable_count;
            if (impl_->init_stable_count >= std::max(1, impl_->config.init_stable_frames)) {
                impl_->clean_page_bgr = rectified_bgr.clone();
                impl_->clean_page_norm = norm_gray.clone();
                impl_->resetTileCounts();
                impl_->has_clean_page = true;
                result.state = PageActionState::Idle;
                return result;
            }
        } else {
            impl_->init_stable_count = 0;
        }
        result.state = PageActionState::Initializing;
        return result;
    }

    // Compare current normalized page against clean_page_norm.
    cv::Mat darker_diff;
    cv::Mat lighter_diff;
    cv::subtract(impl_->clean_page_norm, norm_gray, darker_diff);
    cv::subtract(norm_gray, impl_->clean_page_norm, lighter_diff);

    const auto dark_thresh = static_cast<unsigned char>(std::clamp(impl_->config.ink_dark_threshold, 1.0F, 255.0F));
    const auto light_thresh = static_cast<unsigned char>(std::clamp(impl_->config.erase_light_threshold, 1.0F, 255.0F));

    cv::Mat darker_mask = darker_diff >= dark_thresh;
    cv::Mat lighter_mask = lighter_diff >= light_thresh;
    cv::Mat raw_diff_mask;
    cv::bitwise_or(darker_mask, lighter_mask, raw_diff_mask);

    const cv::Mat open_kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    cv::Mat diff_mask;
    cv::morphologyEx(raw_diff_mask, diff_mask, cv::MORPH_OPEN, open_kernel);

    const int changed_pixels = cv::countNonZero(diff_mask);
    result.pending_diff_fraction = static_cast<float>(changed_pixels / total_pixels);

    const int tile_cols = std::max(1, impl_->config.tile_cols);
    const int tile_rows = std::max(1, impl_->config.tile_rows);
    if (impl_->tile_settle_counts.size() != static_cast<std::size_t>(tile_cols * tile_rows)) {
        impl_->resetTileCounts();
    }

    bool has_pen_point = false;
    cv::Point pen_point(-1, -1);
    if (pen != nullptr && pen->status == PenTrackingState::Tracking && pen->tip_normalized.has_value()) {
        has_pen_point = true;
        pen_point.x = static_cast<int>(std::lround(pen->tip_normalized->x * static_cast<float>(width)));
        pen_point.y = static_cast<int>(std::lround(pen->tip_normalized->y * static_cast<float>(height)));
    }

    const int settle_target = std::max(1, impl_->config.settle_frames);
    cv::Mat ready_mask = cv::Mat::zeros(height, width, CV_8UC1);
    std::vector<std::size_t> ready_tile_indices;
    bool any_active = false;
    bool any_settling = false;

    for (int r = 0; r < tile_rows; ++r) {
        const int y0 = (r * height) / tile_rows;
        const int y1 = ((r + 1) * height) / tile_rows;
        for (int c = 0; c < tile_cols; ++c) {
            const int x0 = (c * width) / tile_cols;
            const int x1 = ((c + 1) * width) / tile_cols;
            const cv::Rect tile_rect(x0, y0, std::max(1, x1 - x0), std::max(1, y1 - y0));
            const auto tile_idx = static_cast<std::size_t>(r * tile_cols + c);
            const double tile_area = static_cast<double>(tile_rect.width) * static_cast<double>(tile_rect.height);

            const float tile_motion_frac = static_cast<float>(cv::countNonZero(motion_mask(tile_rect)) / tile_area);
            const bool pen_in_tile =
                has_pen_point && expandRectWithPadding(tile_rect, width, height, 0.25F, 12).contains(pen_point);

            if (tile_motion_frac >= impl_->config.tile_motion_area_threshold || pen_in_tile) {
                impl_->tile_settle_counts[tile_idx] = 0;
                any_active = true;
                continue;
            }

            if (cv::countNonZero(diff_mask(tile_rect)) == 0) {
                impl_->tile_settle_counts[tile_idx] = 0;
                continue;
            }

            ++impl_->tile_settle_counts[tile_idx];
            if (impl_->tile_settle_counts[tile_idx] >= settle_target) {
                ready_mask(tile_rect).setTo(255);
                ready_tile_indices.push_back(tile_idx);
            } else {
                any_settling = true;
            }
        }
    }

    if (!ready_tile_indices.empty()) {
        cv::Mat ready_diff;
        cv::bitwise_and(diff_mask, ready_mask, ready_diff);
        const int ready_pixels = cv::countNonZero(ready_diff);
        const float ready_fraction = static_cast<float>(ready_pixels / total_pixels);

        if (ready_fraction >= impl_->config.page_replaced_area_threshold) {
            PageDiffEvent event;
            event.event_id = impl_->next_event_id++;
            event.sequence = frame.sequence;
            event.timestamp_ns = frame.timestamp_ns;
            event.kind = PageDiffEventKind::PageReplaced;
            event.bbox_normalized = {0.0F, 0.0F, 1.0F, 1.0F};
            event.changed_area_fraction = ready_fraction;
            event.confidence = std::clamp(paper.confidence, 0.0F, 1.0F);
            if (impl_->config.include_crops) {
                const cv::Rect full_rect(0, 0, width, height);
                event.before_crop = extractCrop(impl_->clean_page_bgr, full_rect);
                event.after_crop = extractCrop(rectified_bgr, full_rect);
            }
            result.events.push_back(std::move(event));
            impl_->clean_page_bgr = rectified_bgr.clone();
            impl_->clean_page_norm = norm_gray.clone();
            impl_->resetTileCounts();
        } else {
            if (ready_pixels >= impl_->config.min_component_pixels) {
                const int dilate_size = std::max(1, impl_->config.merge_dilation_px * 2 + 1);
                const cv::Mat dilate_kernel =
                    cv::getStructuringElement(cv::MORPH_RECT, cv::Size(dilate_size, dilate_size));
                cv::Mat grouped_mask;
                cv::dilate(ready_diff, grouped_mask, dilate_kernel);

                cv::Mat labels;
                cv::Mat stats;
                cv::Mat centroids;
                const int num_labels =
                    cv::connectedComponentsWithStats(grouped_mask, labels, stats, centroids, 8, CV_32S);

                for (int label = 1; label < num_labels; ++label) {
                    const int rx = stats.at<int>(label, cv::CC_STAT_LEFT);
                    const int ry = stats.at<int>(label, cv::CC_STAT_TOP);
                    const int rw = stats.at<int>(label, cv::CC_STAT_WIDTH);
                    const int rh = stats.at<int>(label, cv::CC_STAT_HEIGHT);
                    const cv::Rect group_roi(rx, ry, rw, rh);

                    cv::Mat comp_mask = (labels(group_roi) == label);
                    cv::Mat local_diff;
                    cv::bitwise_and(ready_diff(group_roi), comp_mask, local_diff);

                    const int local_pixels = cv::countNonZero(local_diff);
                    if (local_pixels < impl_->config.min_component_pixels) {
                        continue;
                    }

                    cv::Mat local_dark;
                    cv::Mat local_light;
                    cv::bitwise_and(darker_mask(group_roi), local_diff, local_dark);
                    cv::bitwise_and(lighter_mask(group_roi), local_diff, local_light);
                    const int dark_count = cv::countNonZero(local_dark);
                    const int light_count = cv::countNonZero(local_light);

                    const cv::Rect tight_local = cv::boundingRect(local_diff);
                    const cv::Rect tight_page(
                        rx + tight_local.x, ry + tight_local.y, tight_local.width, tight_local.height);

                    PageDiffEvent event;
                    event.event_id = impl_->next_event_id++;
                    event.sequence = frame.sequence;
                    event.timestamp_ns = frame.timestamp_ns;
                    event.kind = dark_count >= light_count ? PageDiffEventKind::NewInk
                                                           : PageDiffEventKind::ErasedOrCrossed;
                    event.bbox_normalized = {
                        static_cast<float>(tight_page.x) / static_cast<float>(width),
                        static_cast<float>(tight_page.y) / static_cast<float>(height),
                        static_cast<float>(tight_page.x + tight_page.width) / static_cast<float>(width),
                        static_cast<float>(tight_page.y + tight_page.height) / static_cast<float>(height),
                    };
                    event.changed_area_fraction = static_cast<float>(local_pixels / total_pixels);
                    event.confidence = std::clamp(paper.confidence, 0.0F, 1.0F);

                    if (impl_->config.include_crops) {
                        const cv::Rect padded = expandRectWithPadding(tight_page,
                                                                      width,
                                                                      height,
                                                                      impl_->config.crop_padding_fraction,
                                                                      impl_->config.min_crop_padding_px);
                        event.before_crop = extractCrop(impl_->clean_page_bgr, padded);
                        event.after_crop = extractCrop(rectified_bgr, padded);
                    }
                    result.events.push_back(std::move(event));
                }
            }

            // Update clean_page only inside the settled tiles so active hand regions never pollute baseline.
            rectified_bgr.copyTo(impl_->clean_page_bgr, ready_mask);
            norm_gray.copyTo(impl_->clean_page_norm, ready_mask);
            for (const auto idx : ready_tile_indices) {
                impl_->tile_settle_counts[idx] = 0;
            }
        }
    }

    if (any_active) {
        result.state = PageActionState::Active;
    } else if (any_settling) {
        result.state = PageActionState::Settling;
    } else {
        result.state = PageActionState::Idle;
    }
    return result;
}

bool savePageCropPng(const PageCrop& crop, std::string_view path) {
    if (!crop.isValid() || crop.format != PixelFormat::Bgr8 || path.empty()) {
        return false;
    }
    const cv::Mat mat(crop.height, crop.width, CV_8UC3, const_cast<std::byte*>(crop.pixels.data()));
    return cv::imwrite(std::string(path), mat);
}

}  // namespace drawremake
