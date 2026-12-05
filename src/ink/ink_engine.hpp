#pragma once

#include <cstdint>
#include <vector>

#include "contact/contact_classifier.hpp"
#include "core/frame.hpp"
#include "core/geometry.hpp"
#include "tracking/pen_tracker.hpp"

namespace drawremake {

struct InkPoint {
    Point2f position_normalized{};
    TimestampNs timestamp_ns = 0;
    float confidence = 0.0F;
};

enum class InkEventKind {
    StrokeStarted,
    PointCommitted,
    StrokeEnded,
};

struct InkEvent {
    InkEventKind kind = InkEventKind::PointCommitted;
    std::uint64_t stroke_id = 0;
    std::uint64_t sequence = 0;
    TimestampNs timestamp_ns = 0;
    InkPoint point{};
};

struct InkStroke {
    std::uint64_t id = 0;
    std::vector<InkPoint> points;
    bool active = false;
};

struct InkEngineConfig {
    float min_point_spacing_normalized = 0.0015F;
    float min_pen_confidence = 0.20F;
    float min_contact_confidence = 0.20F;
};

class InkEngine {
public:
    InkEngine() = default;
    explicit InkEngine(InkEngineConfig config) : config_(config) {}

    [[nodiscard]] std::vector<InkEvent> update(const PenObservation& pen, const ContactAssessment& contact);
    [[nodiscard]] const std::vector<InkStroke>& strokes() const { return strokes_; }
    void clear();

private:
    void endActiveStroke();

    InkEngineConfig config_;
    std::vector<InkStroke> strokes_;
    std::uint64_t next_stroke_id_ = 1;
};

}  // namespace drawremake
