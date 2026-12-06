#include <gtest/gtest.h>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "capture/opencv_frame_adapter.hpp"
#include "paper/page_diff_engine.hpp"

namespace drawremake {
namespace {

PaperState makeLockedPaper(int width, int height) {
    PaperState paper;
    paper.status = PaperStatus::Locked;
    paper.confidence = 0.95F;
    const Quad src{
        Point2f{0.0F, 0.0F},
        Point2f{static_cast<float>(width), 0.0F},
        Point2f{static_cast<float>(width), static_cast<float>(height)},
        Point2f{0.0F, static_cast<float>(height)},
    };
    const Quad dst{
        Point2f{0.0F, 0.0F},
        Point2f{1.0F, 0.0F},
        Point2f{1.0F, 1.0F},
        Point2f{0.0F, 1.0F},
    };
    paper.corners_image = src;
    paper.image_to_normalized = Homography::fromPointCorrespondences(src, dst);
    return paper;
}

cv::Mat makeBlankPage(int width, int height, int intensity = 235) {
    return cv::Mat(height, width, CV_8UC3, cv::Scalar(intensity, intensity, intensity));
}

PageDiffConfig makeFastTestConfig() {
    PageDiffConfig cfg;
    cfg.rectified_width = 320;
    cfg.rectified_height = 452;
    cfg.init_stable_frames = 2;
    cfg.settle_frames = 3;
    cfg.min_component_pixels = 20;
    cfg.merge_dilation_px = 8;
    return cfg;
}

}  // namespace

TEST(PageDiffEngineTest, TemporaryOcclusionDoesNotTriggerCommit) {
    constexpr int kWidth = 320;
    constexpr int kHeight = 452;
    const PaperState paper = makeLockedPaper(kWidth, kHeight);
    PageDiffEngine engine(makeFastTestConfig());

    const cv::Mat blank = makeBlankPage(kWidth, kHeight);
    std::uint64_t seq = 1;
    for (int i = 0; i < 3; ++i) {
        const auto frame = capture_detail::framePacketFromMat(seq++, static_cast<TimestampNs>(seq * 33'000'000), blank);
        const auto upd = engine.update(frame, paper);
        EXPECT_TRUE(upd.events.empty());
    }

    // Simulate a moving hand occluding the page for several frames.
    for (int i = 0; i < 6; ++i) {
        cv::Mat occluded = blank.clone();
        cv::rectangle(occluded, cv::Rect(40 + i * 15, 120, 90, 140), cv::Scalar(80, 100, 140), cv::FILLED);
        const auto frame = capture_detail::framePacketFromMat(seq++, static_cast<TimestampNs>(seq * 33'000'000), occluded);
        const auto upd = engine.update(frame, paper);
        EXPECT_EQ(upd.state, PageActionState::Active);
        EXPECT_TRUE(upd.events.empty());
    }

    // Hand leaves; page returns to blank. No commit should fire.
    for (int i = 0; i < 6; ++i) {
        const auto frame = capture_detail::framePacketFromMat(seq++, static_cast<TimestampNs>(seq * 33'000'000), blank);
        const auto upd = engine.update(frame, paper);
        EXPECT_TRUE(upd.events.empty());
    }
}

TEST(PageDiffEngineTest, PersistentNewInkCommitsWithAccurateBoundingBoxAndCrops) {
    constexpr int kWidth = 320;
    constexpr int kHeight = 452;
    const PaperState paper = makeLockedPaper(kWidth, kHeight);
    PageDiffEngine engine(makeFastTestConfig());

    const cv::Mat blank = makeBlankPage(kWidth, kHeight);
    std::uint64_t seq = 1;
    for (int i = 0; i < 3; ++i) {
        const auto frame = capture_detail::framePacketFromMat(seq++, static_cast<TimestampNs>(seq * 33'000'000), blank);
        (void)engine.update(frame, paper);
    }

    // Draw a persistent dark stroke in [80..160, 136..180] (normalized ~ [0.25..0.50, 0.30..0.40]).
    cv::Mat with_ink = blank.clone();
    cv::line(with_ink, cv::Point(84, 145), cv::Point(156, 170), cv::Scalar(25, 25, 25), 4);

    // First frame with ink triggers motion -> Active.
    {
        const auto frame = capture_detail::framePacketFromMat(seq++, static_cast<TimestampNs>(seq * 33'000'000), with_ink);
        const auto upd = engine.update(frame, paper);
        EXPECT_EQ(upd.state, PageActionState::Active);
        EXPECT_TRUE(upd.events.empty());
    }

    // Next settle_frames - 1 frames are Settling; the settle_frames-th frame commits.
    std::vector<PageDiffEvent> committed;
    for (int i = 0; i < 4; ++i) {
        const auto frame = capture_detail::framePacketFromMat(seq++, static_cast<TimestampNs>(seq * 33'000'000), with_ink);
        const auto upd = engine.update(frame, paper);
        if (!upd.events.empty()) {
            committed.insert(committed.end(), upd.events.begin(), upd.events.end());
        }
    }

    ASSERT_EQ(committed.size(), 1U);
    const auto& ev = committed.front();
    EXPECT_EQ(ev.kind, PageDiffEventKind::NewInk);
    EXPECT_TRUE(ev.bbox_normalized.isValid());
    EXPECT_NEAR(ev.bbox_normalized.x1, 84.0F / static_cast<float>(kWidth), 0.04F);
    EXPECT_NEAR(ev.bbox_normalized.x2, 156.0F / static_cast<float>(kWidth), 0.04F);
    EXPECT_NEAR(ev.bbox_normalized.y1, 145.0F / static_cast<float>(kHeight), 0.04F);
    EXPECT_NEAR(ev.bbox_normalized.y2, 170.0F / static_cast<float>(kHeight), 0.04F);
    EXPECT_TRUE(ev.after_crop.isValid());
    EXPECT_TRUE(ev.before_crop.isValid());

    // Subsequent identical frames must not re-commit.
    for (int i = 0; i < 4; ++i) {
        const auto frame = capture_detail::framePacketFromMat(seq++, static_cast<TimestampNs>(seq * 33'000'000), with_ink);
        const auto upd = engine.update(frame, paper);
        EXPECT_EQ(upd.state, PageActionState::Idle);
        EXPECT_TRUE(upd.events.empty());
    }
}

TEST(PageDiffEngineTest, PenInsideChangedRegionDelaysCommitUntilPenLeaves) {
    constexpr int kWidth = 320;
    constexpr int kHeight = 452;
    const PaperState paper = makeLockedPaper(kWidth, kHeight);
    PageDiffEngine engine(makeFastTestConfig());

    const cv::Mat blank = makeBlankPage(kWidth, kHeight);
    std::uint64_t seq = 1;
    for (int i = 0; i < 3; ++i) {
        const auto frame = capture_detail::framePacketFromMat(seq++, static_cast<TimestampNs>(seq * 33'000'000), blank);
        (void)engine.update(frame, paper);
    }

    cv::Mat with_ink = blank.clone();
    cv::line(with_ink, cv::Point(100, 200), cv::Point(150, 220), cv::Scalar(20, 20, 20), 4);

    PenObservation pen_on_stroke;
    pen_on_stroke.status = PenTrackingState::Tracking;
    pen_on_stroke.tip_normalized = Point2f{125.0F / static_cast<float>(kWidth), 210.0F / static_cast<float>(kHeight)};

    for (int i = 0; i < 6; ++i) {
        const auto frame = capture_detail::framePacketFromMat(seq++, static_cast<TimestampNs>(seq * 33'000'000), with_ink);
        const auto upd = engine.update(frame, paper, &pen_on_stroke);
        EXPECT_EQ(upd.state, PageActionState::Active);
        EXPECT_TRUE(upd.events.empty());
    }

    // Pen leaves the area -> now it settles and commits.
    PenObservation pen_away;
    pen_away.status = PenTrackingState::Lost;
    bool committed = false;
    for (int i = 0; i < 4; ++i) {
        const auto frame = capture_detail::framePacketFromMat(seq++, static_cast<TimestampNs>(seq * 33'000'000), with_ink);
        const auto upd = engine.update(frame, paper, &pen_away);
        if (!upd.events.empty()) {
            committed = true;
            EXPECT_EQ(upd.events.front().kind, PageDiffEventKind::NewInk);
        }
    }
    EXPECT_TRUE(committed);
}

TEST(PageDiffEngineTest, ErasedInkEmitsErasedOrCrossedEvent) {
    constexpr int kWidth = 320;
    constexpr int kHeight = 452;
    const PaperState paper = makeLockedPaper(kWidth, kHeight);
    PageDiffEngine engine(makeFastTestConfig());

    cv::Mat initial_with_ink = makeBlankPage(kWidth, kHeight);
    cv::line(initial_with_ink, cv::Point(90, 160), cv::Point(180, 160), cv::Scalar(20, 20, 20), 5);

    std::uint64_t seq = 1;
    for (int i = 0; i < 3; ++i) {
        const auto frame =
            capture_detail::framePacketFromMat(seq++, static_cast<TimestampNs>(seq * 33'000'000), initial_with_ink);
        (void)engine.update(frame, paper);
    }

    // Erase the line back to blank paper.
    const cv::Mat erased = makeBlankPage(kWidth, kHeight);
    std::vector<PageDiffEvent> committed;
    for (int i = 0; i < 6; ++i) {
        const auto frame = capture_detail::framePacketFromMat(seq++, static_cast<TimestampNs>(seq * 33'000'000), erased);
        const auto upd = engine.update(frame, paper);
        committed.insert(committed.end(), upd.events.begin(), upd.events.end());
    }

    ASSERT_EQ(committed.size(), 1U);
    EXPECT_EQ(committed.front().kind, PageDiffEventKind::ErasedOrCrossed);
}

TEST(PageDiffEngineTest, UniformIlluminationDropDoesNotTriggerFalseInk) {
    constexpr int kWidth = 320;
    constexpr int kHeight = 452;
    const PaperState paper = makeLockedPaper(kWidth, kHeight);
    PageDiffEngine engine(makeFastTestConfig());

    const cv::Mat bright = makeBlankPage(kWidth, kHeight, 235);
    std::uint64_t seq = 1;
    for (int i = 0; i < 3; ++i) {
        const auto frame = capture_detail::framePacketFromMat(seq++, static_cast<TimestampNs>(seq * 33'000'000), bright);
        (void)engine.update(frame, paper);
    }

    // Smooth global darkening (e.g. cloud / exposure shift).
    const cv::Mat dimmer = makeBlankPage(kWidth, kHeight, 175);
    for (int i = 0; i < 6; ++i) {
        const auto frame = capture_detail::framePacketFromMat(seq++, static_cast<TimestampNs>(seq * 33'000'000), dimmer);
        const auto upd = engine.update(frame, paper);
        EXPECT_TRUE(upd.events.empty());
    }
}

TEST(PageDiffEngineTest, LargePersistentChangeEmitsPageReplaced) {
    constexpr int kWidth = 320;
    constexpr int kHeight = 452;
    const PaperState paper = makeLockedPaper(kWidth, kHeight);
    PageDiffEngine engine(makeFastTestConfig());

    const cv::Mat blank = makeBlankPage(kWidth, kHeight);
    std::uint64_t seq = 1;
    for (int i = 0; i < 3; ++i) {
        const auto frame = capture_detail::framePacketFromMat(seq++, static_cast<TimestampNs>(seq * 33'000'000), blank);
        (void)engine.update(frame, paper);
    }

    // New sheet with dense dark grid covering > 25% of the page.
    cv::Mat dense_page = blank.clone();
    for (int y = 20; y < kHeight - 20; y += 12) {
        cv::line(dense_page, cv::Point(20, y), cv::Point(kWidth - 20, y), cv::Scalar(30, 30, 30), 4);
    }

    std::vector<PageDiffEvent> committed;
    for (int i = 0; i < 6; ++i) {
        const auto frame =
            capture_detail::framePacketFromMat(seq++, static_cast<TimestampNs>(seq * 33'000'000), dense_page);
        const auto upd = engine.update(frame, paper);
        committed.insert(committed.end(), upd.events.begin(), upd.events.end());
    }

    ASSERT_EQ(committed.size(), 1U);
    EXPECT_EQ(committed.front().kind, PageDiffEventKind::PageReplaced);
}

TEST(PageDiffEngineTest, LostPaperTransitionsToPageMoved) {
    constexpr int kWidth = 320;
    constexpr int kHeight = 452;
    PaperState lost_paper;
    lost_paper.status = PaperStatus::Lost;

    PageDiffEngine engine(makeFastTestConfig());
    const cv::Mat blank = makeBlankPage(kWidth, kHeight);
    const auto frame = capture_detail::framePacketFromMat(1, 33'000'000, blank);
    const auto upd = engine.update(frame, lost_paper);
    EXPECT_EQ(upd.state, PageActionState::PageMoved);
    EXPECT_TRUE(upd.events.empty());
}

TEST(PageDiffEngineTest, DegradedPaperSuppressesCommits) {
    constexpr int kWidth = 320;
    constexpr int kHeight = 452;
    const PaperState locked = makeLockedPaper(kWidth, kHeight);
    PaperState degraded = locked;
    degraded.status = PaperStatus::Degraded;

    PageDiffEngine engine(makeFastTestConfig());
    const cv::Mat blank = makeBlankPage(kWidth, kHeight);
    std::uint64_t seq = 1;
    for (int i = 0; i < 3; ++i) {
        const auto frame = capture_detail::framePacketFromMat(seq++, static_cast<TimestampNs>(seq * 33'000'000), blank);
        (void)engine.update(frame, locked);
    }

    cv::Mat with_ink = blank.clone();
    cv::line(with_ink, cv::Point(80, 120), cv::Point(160, 140), cv::Scalar(20, 20, 20), 4);
    for (int i = 0; i < 6; ++i) {
        const auto frame =
            capture_detail::framePacketFromMat(seq++, static_cast<TimestampNs>(seq * 33'000'000), with_ink);
        const auto upd = engine.update(frame, degraded);
        EXPECT_EQ(upd.state, PageActionState::PageMoved);
        EXPECT_TRUE(upd.events.empty());
    }
}

TEST(PageDiffEngineTest, LocalTileSettleCommitsWhileHandMovesElsewhere) {
    constexpr int kWidth = 320;
    constexpr int kHeight = 452;
    const PaperState paper = makeLockedPaper(kWidth, kHeight);
    PageDiffEngine engine(makeFastTestConfig());

    const cv::Mat blank = makeBlankPage(kWidth, kHeight);
    std::uint64_t seq = 1;
    for (int i = 0; i < 3; ++i) {
        const auto frame = capture_detail::framePacketFromMat(seq++, static_cast<TimestampNs>(seq * 33'000'000), blank);
        (void)engine.update(frame, paper);
    }

    // Persistent stroke in top-left while a hand keeps moving in bottom-right.
    std::vector<PageDiffEvent> committed;
    for (int i = 0; i < 6; ++i) {
        cv::Mat frame_img = blank.clone();
        cv::line(frame_img, cv::Point(30, 40), cv::Point(90, 55), cv::Scalar(20, 20, 20), 4);
        cv::rectangle(frame_img, cv::Rect(140 + i * 22, 320, 50, 80), cv::Scalar(90, 100, 130), cv::FILLED);
        const auto frame =
            capture_detail::framePacketFromMat(seq++, static_cast<TimestampNs>(seq * 33'000'000), frame_img);
        const auto upd = engine.update(frame, paper);
        committed.insert(committed.end(), upd.events.begin(), upd.events.end());
    }

    ASSERT_EQ(committed.size(), 1U);
    EXPECT_EQ(committed.front().kind, PageDiffEventKind::NewInk);
    EXPECT_LT(committed.front().bbox_normalized.x2, 0.40F);
    EXPECT_LT(committed.front().bbox_normalized.y2, 0.25F);
}

}  // namespace drawremake
