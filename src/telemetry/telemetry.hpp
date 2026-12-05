#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace drawremake {

enum class Stage : std::size_t {
    Capture = 0,
    Preprocess,
    Paper,
    Tracking,
    Contact,
    Ink,
    Render,
    Total,
    Count,
};

constexpr std::size_t stageIndex(Stage stage) {
    return static_cast<std::size_t>(stage);
}

constexpr std::size_t stageCount() {
    return stageIndex(Stage::Count);
}

struct StageStats {
    std::uint64_t count = 0;
    std::size_t retained_samples = 0;
    double mean_ns = 0.0;
    double p50_ns = 0.0;
    double p95_ns = 0.0;
    double p99_ns = 0.0;
    double max_ns = 0.0;
};

class Telemetry {
public:
    using Clock = std::function<std::int64_t()>;

    explicit Telemetry(std::size_t ring_capacity = 4096, Clock clock = defaultClock);

    void record(Stage stage, double duration_ns);
    [[nodiscard]] StageStats stats(Stage stage) const;
    void reset();

    class ScopedMeasurement {
    public:
        ScopedMeasurement(Telemetry& telemetry, Stage stage)
            : telemetry_(&telemetry), stage_(stage), start_ns_(telemetry.clock_()) {}

        ScopedMeasurement(const ScopedMeasurement&) = delete;
        ScopedMeasurement& operator=(const ScopedMeasurement&) = delete;

        ScopedMeasurement(ScopedMeasurement&& other) noexcept
            : telemetry_(other.telemetry_), stage_(other.stage_), start_ns_(other.start_ns_), active_(other.active_) {
            other.active_ = false;
        }

        ScopedMeasurement& operator=(ScopedMeasurement&&) = delete;

        ~ScopedMeasurement() {
            if (active_ && telemetry_ != nullptr) {
                const std::int64_t end_ns = telemetry_->clock_();
                telemetry_->record(stage_, static_cast<double>(end_ns - start_ns_));
            }
        }

    private:
        Telemetry* telemetry_;
        Stage stage_;
        std::int64_t start_ns_;
        bool active_ = true;
    };

    [[nodiscard]] ScopedMeasurement measure(Stage stage) { return ScopedMeasurement(*this, stage); }

    static std::int64_t defaultClock() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

private:
    struct Ring {
        Ring() : samples(4096, 0.0) {}
        explicit Ring(std::size_t capacity) : samples(capacity, 0.0) {}

        std::vector<double> samples;
        std::size_t next = 0;
        std::uint64_t count = 0;
    };

    static double nearestRankPercentile(std::vector<double> sorted, double percentile);

    Clock clock_;
    std::array<Ring, stageCount()> rings_;
};

}  // namespace drawremake
