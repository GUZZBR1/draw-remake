#include <gtest/gtest.h>

#include "telemetry/telemetry.hpp"

namespace {

using drawremake::Stage;
using drawremake::Telemetry;

TEST(TelemetryTest, AggregatesNearestRankPercentiles) {
    Telemetry telemetry(8);

    telemetry.record(Stage::Paper, 10'000);
    telemetry.record(Stage::Paper, 20'000);
    telemetry.record(Stage::Paper, 30'000);
    telemetry.record(Stage::Paper, 40'000);

    const auto stats = telemetry.stats(Stage::Paper);
    EXPECT_EQ(stats.count, 4U);
    EXPECT_DOUBLE_EQ(stats.mean_ns, 25'000.0);
    EXPECT_DOUBLE_EQ(stats.p50_ns, 20'000.0);
    EXPECT_DOUBLE_EQ(stats.p95_ns, 40'000.0);
    EXPECT_DOUBLE_EQ(stats.p99_ns, 40'000.0);
    EXPECT_DOUBLE_EQ(stats.max_ns, 40'000.0);
}

TEST(TelemetryTest, RetainsOnlyMostRecentSamplesInBoundedRing) {
    Telemetry telemetry(3);

    telemetry.record(Stage::Tracking, 1'000);
    telemetry.record(Stage::Tracking, 2'000);
    telemetry.record(Stage::Tracking, 3'000);
    telemetry.record(Stage::Tracking, 4'000);
    telemetry.record(Stage::Tracking, 5'000);

    const auto stats = telemetry.stats(Stage::Tracking);
    EXPECT_EQ(stats.count, 5U);
    EXPECT_EQ(stats.retained_samples, 3U);
    EXPECT_DOUBLE_EQ(stats.mean_ns, 4'000.0);
    EXPECT_DOUBLE_EQ(stats.p50_ns, 4'000.0);
    EXPECT_DOUBLE_EQ(stats.max_ns, 5'000.0);
}

}  // namespace
