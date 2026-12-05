#include <gtest/gtest.h>

#include <sstream>
#include <string>

#include "app/replay_pipeline.hpp"
#include "capture/synthetic_frame_source.hpp"
#include "core/jsonl.hpp"
#include "paper/paper_tracker.hpp"
#include "telemetry/telemetry.hpp"

namespace {

using drawremake::JsonlWriter;
using drawremake::PaperTracker;
using drawremake::ReplayOptions;
using drawremake::runReplay;
using drawremake::Stage;
using drawremake::SyntheticFrameSource;
using drawremake::SyntheticSceneSpec;
using drawremake::Telemetry;

std::size_t countLines(const std::string& text) {
    std::size_t lines = 0;
    for (const char ch : text) {
        if (ch == '\n') {
            ++lines;
        }
    }
    return lines;
}

TEST(ReplayPipelineTest, ReplaysSyntheticVideoAndEmitsOnePaperRecordPerFrame) {
    SyntheticSceneSpec spec;
    spec.frame_count = 5;
    SyntheticFrameSource source(spec);
    PaperTracker tracker;
    Telemetry telemetry;
    std::ostringstream output;
    JsonlWriter writer(output);

    ReplayOptions options;
    const auto summary = runReplay(source, tracker, telemetry, writer, options);

    EXPECT_EQ(summary.frames_read, 5U);
    EXPECT_EQ(summary.frames_valid, 5U);
    EXPECT_EQ(summary.paper_locked, 3U);
    EXPECT_EQ(summary.paper_detecting, 2U);
    EXPECT_EQ(summary.paper_lost, 0U);
    EXPECT_EQ(countLines(output.str()), 5U);
    EXPECT_NE(output.str().find("\"type\":\"paper\""), std::string::npos);
    EXPECT_EQ(telemetry.stats(Stage::Paper).count, 5U);
    EXPECT_EQ(telemetry.stats(Stage::Total).count, 5U);
}

TEST(ReplayPipelineTest, HonorsFrameLimit) {
    SyntheticSceneSpec spec;
    spec.frame_count = 10;
    SyntheticFrameSource source(spec);
    PaperTracker tracker;
    Telemetry telemetry;
    std::ostringstream output;
    JsonlWriter writer(output);

    ReplayOptions options;
    options.max_frames = 4;
    const auto summary = runReplay(source, tracker, telemetry, writer, options);

    EXPECT_EQ(summary.frames_read, 4U);
    EXPECT_EQ(countLines(output.str()), 4U);
}

}  // namespace
