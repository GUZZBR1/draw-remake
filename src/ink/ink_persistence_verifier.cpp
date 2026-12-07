#include "ink/ink_persistence_verifier.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <map>

#include <opencv2/imgproc.hpp>

namespace drawremake {

struct InkPersistenceVerifier::Impl {
    struct Sample {
        Point2f p;
        std::uint64_t sequence;
        TimestampNs timestamp_ns;
    };
    struct Chunk {
        std::vector<Sample> samples;
        NormalizedRect bbox{};
        cv::Mat baseline;  // CV_32F rectified page before the chunk began
    };
    struct Snapshot {
        std::uint64_t sequence;
        cv::Mat gray;  // CV_32F
    };
    InkPersistenceConfig config;
    std::deque<Snapshot> snapshots;
    std::vector<Sample> current;
    NormalizedRect current_bbox{};
    std::vector<Chunk> pending;
    std::uint64_t frames_seen = 0;
    std::uint64_t last_tracked_sequence = 0;
    std::map<std::size_t, int> stable;  // pending index -> consecutive stable snapshots (rebuilt each time)
};

namespace {

cv::Mat rectify(const FramePacket& frame, const PaperState& paper, const InkPersistenceConfig& config) {
    const cv::Mat view(frame.height, frame.width, frame.format == PixelFormat::Gray8 ? CV_8UC1 : CV_8UC3,
                       const_cast<std::byte*>(frame.data()), static_cast<std::size_t>(frame.stride_bytes));
    cv::Mat gray;
    if (frame.format == PixelFormat::Gray8) {
        gray = view;
    } else {
        cv::cvtColor(view, gray, frame.format == PixelFormat::Bgr8 ? cv::COLOR_BGR2GRAY : cv::COLOR_RGB2GRAY);
    }
    const auto& m = paper.image_to_normalized->matrix();
    const cv::Matx33d homography(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8]);
    const cv::Matx33d scale(config.rect_width, 0, 0, 0, config.rect_height, 0, 0, 0, 1);
    cv::Mat out;
    cv::warpPerspective(gray, out, cv::Mat(scale * homography), cv::Size(config.rect_width, config.rect_height),
                        cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    out.convertTo(out, CV_32F);
    return out;
}

cv::Mat highpass(const cv::Mat& image, float sigma) {
    cv::Mat low;
    cv::GaussianBlur(image, low, cv::Size(0, 0), static_cast<double>(sigma));
    return image - low;
}

}  // namespace

InkPersistenceVerifier::InkPersistenceVerifier(InkPersistenceConfig config)
    : impl_(std::make_unique<Impl>()) {
    impl_->config = config;
}
InkPersistenceVerifier::~InkPersistenceVerifier() = default;
InkPersistenceVerifier::InkPersistenceVerifier(InkPersistenceVerifier&&) noexcept = default;

namespace {

cv::Point2f toPx(const InkPersistenceConfig& c, float x, float y) {
    return {x * static_cast<float>(c.rect_width - 1), y * static_cast<float>(c.rect_height - 1)};
}

cv::Rect boxPx(const InkPersistenceConfig& c, const NormalizedRect& b) {
    const int margin = c.ring_radius_px + 2;
    const cv::Point2f lo = toPx(c, b.x1, b.y1);
    const cv::Point2f hi = toPx(c, b.x2, b.y2);
    return cv::Rect(cv::Point(static_cast<int>(lo.x) - margin, static_cast<int>(lo.y) - margin),
                    cv::Point(static_cast<int>(hi.x) + margin + 1, static_cast<int>(hi.y) + margin + 1)) &
           cv::Rect(0, 0, c.rect_width, c.rect_height);
}

float distanceToBox(const NormalizedRect& b, const Point2f& p) {
    const float dx = std::max({b.x1 - p.x, 0.0F, p.x - b.x2});
    const float dy = std::max({b.y1 - p.y, 0.0F, p.y - b.y2});
    return std::hypot(dx, dy);
}

InkPersistenceResult judge(const InkPersistenceConfig& c, const InkPersistenceVerifier::Impl::Chunk& chunk,
                           const cv::Mat& now) {
    InkPersistenceResult result;
    result.first_sequence = chunk.samples.front().sequence;
    result.sequence = chunk.samples.back().sequence;
    result.timestamp_ns = chunk.samples.back().timestamp_ns;
    result.samples = static_cast<int>(chunk.samples.size());
    result.bbox_normalized = chunk.bbox;
    cv::Mat path = cv::Mat::zeros(c.rect_height, c.rect_width, CV_8U);
    cv::Point2f last = toPx(c, chunk.samples[0].p.x, chunk.samples[0].p.y);
    for (const auto& sample : chunk.samples) {
        const cv::Point2f q = toPx(c, sample.p.x, sample.p.y);
        cv::line(path, last, q, 255, 1);
        last = q;
    }
    const auto grow = [&path](int r) {
        cv::Mat out;
        cv::dilate(path, out, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * r + 1, 2 * r + 1)));
        return out;
    };
    const cv::Mat near = grow(c.path_radius_px);
    const cv::Mat ring = grow(c.ring_radius_px) - grow(c.path_radius_px + 3);
    const cv::Mat darkening = highpass(chunk.baseline, c.highpass_sigma) - highpass(now, c.highpass_sigma);
    cv::Mat dark;
    cv::compare(darkening, static_cast<double>(c.pixel_dark_threshold), dark, cv::CMP_GT);
    if (cv::countNonZero(near) > 0 && cv::countNonZero(ring) > 0) {
        result.on_path_darkening = static_cast<float>(cv::mean(darkening, near)[0]);
        result.off_path_darkening = static_cast<float>(cv::mean(darkening, ring)[0]);
        result.on_path_dark_fraction =
            static_cast<float>(cv::countNonZero(dark & near)) / static_cast<float>(cv::countNonZero(near));
        result.confirmed = result.on_path_dark_fraction >= c.min_on_path_dark_fraction &&
                           result.on_path_darkening - result.off_path_darkening >= c.min_contrast;
    }
    return result;
}

}  // namespace

std::vector<InkPersistenceResult> InkPersistenceVerifier::update(const FramePacket& frame, const PaperState& paper,
                                                                 const PenObservation* pen) {
    Impl& s = *impl_;
    const InkPersistenceConfig& c = s.config;
    ++s.frames_seen;
    std::vector<InkPersistenceResult> results;
    if (!frame.isValid() || !paper.image_to_normalized.has_value()) {
        return results;
    }
    const bool pen_tracked = pen != nullptr && pen->tip_visible && pen->tip_normalized.has_value();
    std::optional<Point2f> tip;
    if (pen_tracked) {
        tip = Point2f{std::clamp(pen->tip_normalized->x, 0.0F, 1.0F), std::clamp(pen->tip_normalized->y, 0.0F, 1.0F)};
        s.last_tracked_sequence = frame.sequence;
        auto& bb = s.current_bbox;
        bb = s.current.empty() ? NormalizedRect{tip->x, tip->y, tip->x, tip->y}
                               : NormalizedRect{std::min(bb.x1, tip->x), std::min(bb.y1, tip->y),
                                                std::max(bb.x2, tip->x), std::max(bb.y2, tip->y)};
        s.current.push_back({*tip, frame.sequence, frame.timestamp_ns});
    }
    const bool untracked_long = !pen_tracked && frame.sequence > s.last_tracked_sequence + static_cast<std::uint64_t>(c.settle_frames);

    // Close the running chunk (full, or the pen is gone) and pin the baseline that predates it.
    if (!s.current.empty() && (static_cast<int>(s.current.size()) >= c.chunk_samples || untracked_long)) {
        Impl::Chunk chunk;
        chunk.samples = std::move(s.current);
        chunk.bbox = s.current_bbox;
        s.current.clear();
        const std::uint64_t first = chunk.samples.front().sequence;
        for (auto it = s.snapshots.rbegin(); it != s.snapshots.rend(); ++it) {
            if (it->sequence + static_cast<std::uint64_t>(c.baseline_lead_frames) <= first) {
                chunk.baseline = it->gray;
                break;
            }
        }
        if (!chunk.baseline.empty() && static_cast<int>(chunk.samples.size()) >= c.min_samples) {
            if (static_cast<int>(s.pending.size()) >= c.max_pending_chunks) {
                s.pending.erase(s.pending.begin());
            }
            s.pending.push_back(std::move(chunk));
        }
    }

    // Snapshot cadence: the clean-page memory, and the stability check for pending regions.
    if (s.frames_seen % static_cast<std::uint64_t>(c.snapshot_every_frames) != 0) {
        return results;
    }
    cv::Mat now = rectify(frame, paper, c);
    const cv::Mat previous = s.snapshots.empty() ? cv::Mat() : s.snapshots.back().gray;
    s.snapshots.push_back({frame.sequence, now});
    while (static_cast<int>(s.snapshots.size()) > c.snapshot_capacity) {
        s.snapshots.pop_front();
    }
    for (std::size_t i = 0; i < s.pending.size();) {
        auto& chunk = s.pending[i];
        const bool region_clear = !tip.has_value() ? untracked_long : distanceToBox(chunk.bbox, *tip) >= c.clear_distance;
        const cv::Rect box = boxPx(c, chunk.bbox);
        bool stable = false;
        if (region_clear && !previous.empty() && box.area() > 0) {
            stable = cv::mean(cv::abs(now(box) - previous(box)))[0] <= static_cast<double>(c.stable_max_diff);
        }
        int& count = s.stable[i];
        count = stable ? count + 1 : 0;
        if (count >= c.stable_snapshots) {
            results.push_back(judge(c, chunk, now));
            s.pending.erase(s.pending.begin() + static_cast<std::ptrdiff_t>(i));
            s.stable.clear();  // indices shifted; stability is re-earned (two snapshots, ~10 frames)
            continue;
        }
        ++i;
    }
    return results;
}

}  // namespace drawremake
