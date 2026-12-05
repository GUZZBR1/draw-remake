#include "ink/ink_engine.hpp"

#include <cmath>

namespace drawremake {
namespace {

bool insidePaper(const Point2f& point) {
    return point.x >= 0.0F && point.x <= 1.0F && point.y >= 0.0F && point.y <= 1.0F;
}

float normalizedDistance(const Point2f& a, const Point2f& b) {
    return std::hypot(a.x - b.x, a.y - b.y);
}

}  // namespace

std::vector<InkEvent> InkEngine::update(const PenObservation& pen, const ContactAssessment& contact) {
    std::vector<InkEvent> events;
    const bool drawable = contact.touch_committed && contact.state == ContactState::Touch &&
                          contact.confidence >= config_.min_contact_confidence && pen.tip_visible &&
                          pen.status == PenTrackingState::Tracking && pen.confidence >= config_.min_pen_confidence &&
                          pen.tip_normalized.has_value() && insidePaper(*pen.tip_normalized);
    if (!drawable) {
        if (!strokes_.empty() && strokes_.back().active) {
            strokes_.back().active = false;
            events.push_back({InkEventKind::StrokeEnded, strokes_.back().id, pen.sequence, pen.timestamp_ns, {}});
        }
        return events;
    }

    if (strokes_.empty() || !strokes_.back().active) {
        InkStroke stroke;
        stroke.id = next_stroke_id_++;
        stroke.active = true;
        const std::uint64_t id = stroke.id;
        strokes_.push_back(std::move(stroke));
        events.push_back({InkEventKind::StrokeStarted, id, pen.sequence, pen.timestamp_ns, {}});
    }

    InkStroke& active = strokes_.back();
    if (!active.points.empty() &&
        normalizedDistance(active.points.back().position_normalized, *pen.tip_normalized) <
            config_.min_point_spacing_normalized) {
        return events;
    }

    InkPoint point;
    point.position_normalized = *pen.tip_normalized;
    point.timestamp_ns = pen.timestamp_ns;
    point.confidence = pen.confidence * contact.confidence;
    active.points.push_back(point);
    events.push_back({InkEventKind::PointCommitted, active.id, pen.sequence, pen.timestamp_ns, point});
    return events;
}

void InkEngine::endActiveStroke() {
    if (!strokes_.empty() && strokes_.back().active) {
        strokes_.back().active = false;
    }
}

void InkEngine::clear() {
    strokes_.clear();
    next_stroke_id_ = 1;
}

}  // namespace drawremake
