#include "app/replay_pipeline.hpp"

#include <chrono>
#include <thread>

namespace drawremake {
namespace {

void paceRealtimeFrame(const FramePacket& frame,
                       bool& has_first_timestamp,
                       TimestampNs& first_timestamp_ns,
                       std::chrono::steady_clock::time_point& wall_start) {
    if (!has_first_timestamp) {
        first_timestamp_ns = frame.timestamp_ns;
        wall_start = std::chrono::steady_clock::now();
        has_first_timestamp = true;
        return;
    }

    const auto media_offset = std::chrono::nanoseconds(frame.timestamp_ns - first_timestamp_ns);
    if (media_offset.count() <= 0) {
        return;
    }
    const auto target = wall_start + media_offset;
    const auto now = std::chrono::steady_clock::now();
    if (target > now) {
        std::this_thread::sleep_until(target);
    }
}

}  // namespace

ReplaySummary runReplay(FrameSource& source,
                        PaperTracker& paper_tracker,
                        Telemetry& telemetry,
                        JsonlWriter& output,
                        const ReplayOptions& options,
                        PenTracker* pen_tracker) {
    ReplaySummary summary;
    bool has_first_timestamp = false;
    TimestampNs first_timestamp_ns = 0;
    std::chrono::steady_clock::time_point wall_start;

    while (options.max_frames <= 0 || summary.frames_read < static_cast<std::uint64_t>(options.max_frames)) {
        const auto frame = source.next();
        if (!frame.has_value()) {
            break;
        }

        if (options.realtime) {
            paceRealtimeFrame(*frame, has_first_timestamp, first_timestamp_ns, wall_start);
        }

        ++summary.frames_read;
        if (frame->isValid()) {
            ++summary.frames_valid;
        }

        const auto total_measurement = telemetry.measure(Stage::Total);
        PaperState state;
        {
            const auto paper_measurement = telemetry.measure(Stage::Paper);
            state = paper_tracker.update(*frame);
        }

        switch (state.status) {
            case PaperStatus::Lost:
                ++summary.paper_lost;
                break;
            case PaperStatus::Detecting:
                ++summary.paper_detecting;
                break;
            case PaperStatus::Locked:
                ++summary.paper_locked;
                break;
            case PaperStatus::Degraded:
                ++summary.paper_degraded;
                break;
        }
        output.writePaperState(state);

        if (pen_tracker != nullptr) {
            PenObservation pen_observation;
            {
                const auto tracking_measurement = telemetry.measure(Stage::Tracking);
                pen_observation = pen_tracker->update(*frame, state);
            }
            switch (pen_observation.status) {
                case PenTrackingState::Lost:
                    ++summary.pen_lost;
                    break;
                case PenTrackingState::Acquiring:
                    ++summary.pen_acquiring;
                    break;
                case PenTrackingState::Tracking:
                    ++summary.pen_tracking;
                    break;
                case PenTrackingState::Coasting:
                    ++summary.pen_coasting;
                    break;
                case PenTrackingState::Occluded:
                    ++summary.pen_occluded;
                    break;
            }
            output.writePenObservation(pen_observation);
        }
    }

    return summary;
}

}  // namespace drawremake
