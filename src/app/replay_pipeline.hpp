#pragma once

#include <cstdint>

#include "capture/frame_source.hpp"
#include "core/jsonl.hpp"
#include "paper/paper_tracker.hpp"
#include "telemetry/telemetry.hpp"

namespace drawremake {

struct ReplayOptions {
    int max_frames = 0;
    bool realtime = false;
};

struct ReplaySummary {
    std::uint64_t frames_read = 0;
    std::uint64_t frames_valid = 0;
    std::uint64_t paper_lost = 0;
    std::uint64_t paper_detecting = 0;
    std::uint64_t paper_locked = 0;
    std::uint64_t paper_degraded = 0;
};

ReplaySummary runReplay(FrameSource& source,
                        PaperTracker& paper_tracker,
                        Telemetry& telemetry,
                        JsonlWriter& output,
                        const ReplayOptions& options);

}  // namespace drawremake
