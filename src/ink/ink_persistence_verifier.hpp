#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "core/frame.hpp"
#include "core/geometry.hpp"
#include "paper/paper_tracker.hpp"
#include "tracking/pen_tracker.hpp"

namespace drawremake {

struct InkPersistenceConfig {
    int rect_width = 320;             // rectified page grid (A4-ish)
    int rect_height = 452;
    int snapshot_every_frames = 5;    // rectified page snapshots (clean-page memory)
    int snapshot_capacity = 60;       // 300 frames of history
    int baseline_lead_frames = 10;    // baseline must predate the chunk's first sample by this much
    int chunk_samples = 20;           // trajectory is judged in chunks so hovering does not dilute real strokes
    int min_samples = 6;
    float clear_distance = 0.25F;     // normalized: pen farther than this from the chunk bbox = region left alone
    int settle_frames = 30;           // or pen untracked this long
    int stable_snapshots = 2;         // consecutive snapshots with no change inside the chunk bbox
    float stable_max_diff = 1.5F;     // mean |snapshot - previous| gray levels inside the bbox
    int max_pending_chunks = 12;
    float highpass_sigma = 5.0F;      // removes smooth shadows/illumination; ink is thin
    int path_radius_px = 3;           // rectified px around the trajectory counted as "on path"
    int ring_radius_px = 12;
    float pixel_dark_threshold = 10.0F;   // high-pass gray levels for a pixel to count as new ink
    float min_on_path_dark_fraction = 0.25F;
    float min_contrast = 6.0F;        // on-path minus off-path mean darkening
};

struct InkPersistenceResult {
    std::uint64_t first_sequence = 0;  // first tracked tip sample of the judged trajectory
    std::uint64_t sequence = 0;
    TimestampNs timestamp_ns = 0;
    NormalizedRect bbox_normalized{};
    int samples = 0;
    float on_path_darkening = 0.0F;
    float off_path_darkening = 0.0F;
    float on_path_dark_fraction = 0.0F;
    bool confirmed = false;   // persistent ink compatible with the trajectory
};

// Linha C. The page is the memory: remember the clean rectified page, record where the tip went, and only
// after the pen/hand has left the region and the region is stable compare before/after. Persistent ink is
// delayed confirmation, never the evidence that starts a stroke. Never compares while the pen is tracked.
class InkPersistenceVerifier {
public:
    explicit InkPersistenceVerifier(InkPersistenceConfig config = {});
    ~InkPersistenceVerifier();
    InkPersistenceVerifier(InkPersistenceVerifier&&) noexcept;

    // One result per judged trajectory chunk, emitted once the region has settled.
    [[nodiscard]] std::vector<InkPersistenceResult> update(const FramePacket& frame, const PaperState& paper,
                                                             const PenObservation* pen);

private:
public:
    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace drawremake
