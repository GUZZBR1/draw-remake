#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <stdexcept>

#include "capture/frame_source.hpp"
#include "capture/synthetic_frame_source.hpp"
#include "capture/video_file_frame_source.hpp"

namespace {

using drawremake::SyntheticFrameSource;
using drawremake::SyntheticSceneSpec;
using drawremake::VideoFileFrameSource;

TEST(SyntheticFrameSourceTest, ProducesConfiguredFramesWithDeterministicTimestamps) {
    SyntheticSceneSpec spec;
    spec.width = 320;
    spec.height = 240;
    spec.fps = 50;
    spec.frame_count = 3;

    SyntheticFrameSource source(spec);

    const auto first = source.next();
    ASSERT_TRUE(first.has_value());
    EXPECT_TRUE(first->isValid());
    EXPECT_EQ(first->sequence, 0U);
    EXPECT_EQ(first->timestamp_ns, 0);
    EXPECT_EQ(first->width, 320);
    EXPECT_EQ(first->height, 240);

    const auto second = source.next();
    ASSERT_TRUE(second.has_value());
    EXPECT_EQ(second->sequence, 1U);
    EXPECT_EQ(second->timestamp_ns, 20'000'000);

    const auto third = source.next();
    ASSERT_TRUE(third.has_value());
    EXPECT_EQ(third->sequence, 2U);
    EXPECT_EQ(third->timestamp_ns, 40'000'000);

    EXPECT_FALSE(source.next().has_value());
}

TEST(SyntheticFrameSourceTest, SameSpecProducesByteIdenticalFrames) {
    SyntheticSceneSpec spec;
    spec.width = 160;
    spec.height = 120;
    spec.frame_count = 2;

    SyntheticFrameSource first_source(spec);
    SyntheticFrameSource second_source(spec);
    const auto first = first_source.next();
    const auto second = second_source.next();
    ASSERT_TRUE(first.has_value());
    ASSERT_TRUE(second.has_value());
    ASSERT_NE(first->storage, nullptr);
    ASSERT_NE(second->storage, nullptr);

    EXPECT_EQ(*first->storage, *second->storage);
}

TEST(VideoFileFrameSourceTest, RejectsMissingInputAtConstruction) {
    EXPECT_THROW(
        {
            VideoFileFrameSource source("tests/fixtures/does-not-exist.mp4");
            (void)source;
        },
        std::runtime_error);
}

TEST(VideoFileFrameSourceTest, ReadsEncodedVideoWithDeterministicFrameTiming) {
    const auto path = std::filesystem::temp_directory_path() / "drawremake-video-source-test.avi";
    std::filesystem::remove(path);

    cv::VideoWriter writer(path.string(), cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 25.0, cv::Size(64, 48), true);
    ASSERT_TRUE(writer.isOpened());
    for (int frame_index = 0; frame_index < 3; ++frame_index) {
        cv::Mat image(48, 64, CV_8UC3, cv::Scalar(20 + frame_index, 30, 40));
        writer.write(image);
    }
    writer.release();

    {
        VideoFileFrameSource source(path.string());
        const auto first = source.next();
        ASSERT_TRUE(first.has_value());
        EXPECT_TRUE(first->isValid());
        EXPECT_EQ(first->sequence, 0U);
        EXPECT_EQ(first->timestamp_ns, 0);
        EXPECT_EQ(first->width, 64);
        EXPECT_EQ(first->height, 48);

        const auto second = source.next();
        ASSERT_TRUE(second.has_value());
        EXPECT_EQ(second->sequence, 1U);
        EXPECT_EQ(second->timestamp_ns, 40'000'000);

        ASSERT_TRUE(source.next().has_value());
        EXPECT_FALSE(source.next().has_value());
    }

    std::filesystem::remove(path);
}

TEST(FrameSourcesTest, SyntheticInkRemainsVisibleWhilePenIsHidden) {
    auto darkPixelCount = [](const drawremake::FramePacket& frame) {
        int count = 0;
        for (int y = 0; y < frame.height; ++y) {
            const auto* row = frame.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(frame.stride_bytes);
            for (int x = 0; x < frame.width; ++x) {
                const auto* bgr = row + static_cast<std::size_t>(x) * 3U;
                if (static_cast<int>(bgr[0]) + static_cast<int>(bgr[1]) + static_cast<int>(bgr[2]) < 180) {
                    ++count;
                }
            }
        }
        return count;
    };

    drawremake::SyntheticSceneSpec spec;
    spec.frame_count = 7;
    spec.pen_enabled = true;
    spec.pen_contact_enabled = true;
    spec.ink_enabled = true;
    spec.pen_hidden_start_frame = 4;
    spec.pen_hidden_end_frame = 7;
    drawremake::SyntheticFrameSource inked(spec);
    drawremake::FramePacket hidden_inked_frame;
    while (const auto frame = inked.next()) {
        if (frame->sequence == 5) {
            hidden_inked_frame = *frame;
        }
    }

    spec.ink_enabled = false;
    drawremake::SyntheticFrameSource uninked(spec);
    drawremake::FramePacket hidden_uninked_frame;
    while (const auto frame = uninked.next()) {
        if (frame->sequence == 5) {
            hidden_uninked_frame = *frame;
        }
    }

    EXPECT_GT(darkPixelCount(hidden_inked_frame), darkPixelCount(hidden_uninked_frame) + 20);
}

}  // namespace
