#include "paper/paper_tracker.hpp"

namespace drawremake {

std::string_view toString(PaperStatus status) {
    switch (status) {
        case PaperStatus::Lost:
            return "lost";
        case PaperStatus::Detecting:
            return "detecting";
        case PaperStatus::Locked:
            return "locked";
        case PaperStatus::Degraded:
            return "degraded";
    }
    return "unknown";
}

PaperState PaperTracker::update(const FramePacket& frame) {
    PaperState state;
    state.sequence = frame.sequence;
    state.timestamp_ns = frame.timestamp_ns;
    state.status = PaperStatus::Lost;
    return state;
}

}  // namespace drawremake
