#include "telemetry/telemetry.hpp"

#include <algorithm>
#include <cmath>

namespace drawremake {

Telemetry::Telemetry(std::size_t ring_capacity, Clock clock) : clock_(std::move(clock)), rings_{} {
    const std::size_t capacity = std::max<std::size_t>(1, ring_capacity);
    for (auto& ring : rings_) {
        ring = Ring(capacity);
    }
}

void Telemetry::record(Stage stage, double duration_ns) {
    if (stage == Stage::Count) {
        return;
    }
    auto& ring = rings_[stageIndex(stage)];
    ring.samples[ring.next] = duration_ns;
    ring.next = (ring.next + 1) % ring.samples.size();
    ++ring.count;
}

StageStats Telemetry::stats(Stage stage) const {
    StageStats result;
    if (stage == Stage::Count) {
        return result;
    }

    const auto& ring = rings_[stageIndex(stage)];
    result.count = ring.count;
    result.retained_samples = std::min<std::size_t>(ring.samples.size(), static_cast<std::size_t>(ring.count));
    if (result.retained_samples == 0) {
        return result;
    }

    std::vector<double> retained;
    retained.reserve(result.retained_samples);
    if (ring.count < ring.samples.size()) {
        retained.insert(retained.end(), ring.samples.begin(), ring.samples.begin() + static_cast<std::ptrdiff_t>(result.retained_samples));
    } else {
        retained = ring.samples;
    }

    double sum = 0.0;
    for (const double value : retained) {
        sum += value;
    }
    result.mean_ns = sum / static_cast<double>(retained.size());

    std::sort(retained.begin(), retained.end());
    result.p50_ns = nearestRankPercentile(retained, 0.50);
    result.p95_ns = nearestRankPercentile(retained, 0.95);
    result.p99_ns = nearestRankPercentile(retained, 0.99);
    result.max_ns = retained.back();
    return result;
}

void Telemetry::reset() {
    for (auto& ring : rings_) {
        std::fill(ring.samples.begin(), ring.samples.end(), 0.0);
        ring.next = 0;
        ring.count = 0;
    }
}

double Telemetry::nearestRankPercentile(std::vector<double> sorted, double percentile) {
    if (sorted.empty()) {
        return 0.0;
    }
    const double rank = std::ceil(percentile * static_cast<double>(sorted.size()));
    const std::size_t index = static_cast<std::size_t>(std::max(1.0, rank)) - 1;
    return sorted[std::min(index, sorted.size() - 1)];
}

}  // namespace drawremake
