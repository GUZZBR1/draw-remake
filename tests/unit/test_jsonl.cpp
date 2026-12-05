#include <gtest/gtest.h>

#include <sstream>

#include "core/jsonl.hpp"
#include "paper/paper_tracker.hpp"

namespace {

using drawremake::JsonlWriter;
using drawremake::PaperState;
using drawremake::PaperStatus;

TEST(JsonlWriterTest, WritesOneDeterministicPaperStateObjectPerLine) {
    PaperState state;
    state.status = PaperStatus::Locked;
    state.sequence = 7;
    state.timestamp_ns = 123'456'789;
    state.confidence = 0.875F;
    state.corners_image = {{{10.0F, 20.0F}, {110.0F, 20.0F}, {110.0F, 90.0F}, {10.0F, 90.0F}}};

    std::ostringstream output;
    JsonlWriter writer(output);
    writer.writePaperState(state);

    EXPECT_EQ(output.str(),
              "{\"type\":\"paper\",\"sequence\":7,\"timestamp_ns\":123456789,\"status\":\"locked\","
              "\"confidence\":0.875000,\"corners_image\":[[10.000000,20.000000],[110.000000,20.000000],"
              "[110.000000,90.000000],[10.000000,90.000000]]}\n");
}

TEST(JsonlWriterTest, EscapesStringValues) {
    EXPECT_EQ(JsonlWriter::escape(R"(a"b\c
d)"), "a\\\"b\\\\c\\nd");
}

}  // namespace
