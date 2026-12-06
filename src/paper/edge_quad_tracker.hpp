#pragma once

#include <array>
#include <optional>

#include "core/frame.hpp"
#include "core/geometry.hpp"

namespace drawremake {

struct EdgeQuadTrackerConfig {
    int search_radius_px = 24;
    float min_edge_contrast = 35.0F;
    float inlier_distance_px = 2.5F;
    float min_side_support = 0.2F;
    float max_corner_step_px = 40.0F;
    int iterations = 2;
};

struct EdgeQuadFit {
    Quad corners{};
    float support = 0.0F;  // mean fraction of edge samples that agree, [0, 1]
};

// Refines a calibrated sheet quad (clockwise from top-left) against the bright-to-dark
// transition along each side. At most one side may be unsupported (occluded); it keeps
// its previous line. Returns nullopt instead of guessing when evidence is insufficient.
[[nodiscard]] std::optional<EdgeQuadFit> trackQuadEdges(const FramePacket& frame,
                                                        const Quad& previous,
                                                        const EdgeQuadTrackerConfig& config = {});

}  // namespace drawremake
