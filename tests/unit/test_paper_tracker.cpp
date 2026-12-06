#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "capture/synthetic_frame_source.hpp"
#include "core/corner_ordering.hpp"
#include "core/frame.hpp"
#include "core/homography.hpp"
#include "paper/page_diff_engine.hpp"
#include "paper/paper_tracker.hpp"

namespace {

using drawremake::FramePacket;
using drawremake::Homography;
using drawremake::PageActionState;
using drawremake::PageDiffConfig;
using drawremake::PageDiffEngine;
using drawremake::PaperState;
using drawremake::PaperStatus;
using drawremake::PaperTracker;
using drawremake::PaperTrackerConfig;
using drawremake::PixelFormat;
using drawremake::Point2f;
using drawremake::Quad;
using drawremake::SyntheticFrameSource;
using drawremake::SyntheticSceneSpec;

Quad expectedCornersInPixels(const SyntheticSceneSpec& spec) {
    Quad corners{};
    for (std::size_t i = 0; i < corners.size(); ++i) {
        corners[i].x = spec.paper_corners_normalized[i].x * static_cast<float>(spec.width - 1);
        corners[i].y = spec.paper_corners_normalized[i].y * static_cast<float>(spec.height - 1);
    }
    return corners;
}

void expectCornersNear(const Quad& actual, const Quad& expected, float tolerance) {
    for (std::size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i].x, expected[i].x, tolerance) << "corner " << i << " x";
        EXPECT_NEAR(actual[i].y, expected[i].y, tolerance) << "corner " << i << " y";
    }
}

Point2f lineIntersection(const Point2f& a1, const Point2f& a2, const Point2f& b1, const Point2f& b2) {
    const float a_dx = a2.x - a1.x;
    const float a_dy = a2.y - a1.y;
    const float b_dx = b2.x - b1.x;
    const float b_dy = b2.y - b1.y;
    const float denominator = a_dx * b_dy - a_dy * b_dx;
    const float t = ((b1.x - a1.x) * b_dy - (b1.y - a1.y) * b_dx) / denominator;
    return {a1.x + t * a_dx, a1.y + t * a_dy};
}

FramePacket makeUniformDarkFrame(std::uint64_t sequence, int width = 640, int height = 480) {
    const int stride = width * 3;
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height), std::byte{52});
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 16'666'666, width,
                                   height, PixelFormat::Bgr8, std::move(pixels), stride);
}

TEST(PaperTrackerTest, DetectsSyntheticPaperCornersAndComputesHomography) {
    SyntheticSceneSpec spec;
    spec.frame_count = 1;
    SyntheticFrameSource source(spec);
    const auto frame = source.next();
    ASSERT_TRUE(frame.has_value());

    PaperTracker tracker;
    const PaperState state = tracker.update(*frame);

    EXPECT_NE(state.status, PaperStatus::Lost);
    ASSERT_TRUE(state.image_to_normalized.has_value());
    EXPECT_GT(state.confidence, 0.5F);
    expectCornersNear(state.corners_image, expectedCornersInPixels(spec), 6.0F);
}

TEST(PaperTrackerTest, LocksAfterConsecutiveDetectionsAndMapsCenterToNormalizedCenter) {
    SyntheticSceneSpec spec;
    spec.frame_count = 3;
    SyntheticFrameSource source(spec);
    PaperTracker tracker;

    PaperState state;
    for (int i = 0; i < 3; ++i) {
        const auto frame = source.next();
        ASSERT_TRUE(frame.has_value());
        state = tracker.update(*frame);
    }

    EXPECT_EQ(state.status, PaperStatus::Locked);
    ASSERT_TRUE(state.image_to_normalized.has_value());

    const Quad corners = expectedCornersInPixels(spec);
    const Point2f projective_center = lineIntersection(corners[0], corners[2], corners[1], corners[3]);
    const Point2f normalized_center = state.image_to_normalized->apply(projective_center);
    EXPECT_NEAR(normalized_center.x, 0.5F, 0.02F);
    EXPECT_NEAR(normalized_center.y, 0.5F, 0.02F);
}

TEST(PaperTrackerTest, DegradesBrieflyThenLosesPaperWhenDetectionDisappears) {
    SyntheticSceneSpec spec;
    spec.frame_count = 3;
    SyntheticFrameSource source(spec);
    PaperTracker tracker;

    PaperState state;
    for (int i = 0; i < 3; ++i) {
        const auto frame = source.next();
        ASSERT_TRUE(frame.has_value());
        state = tracker.update(*frame);
    }
    ASSERT_EQ(state.status, PaperStatus::Locked);

    // Missing detections are first absorbed by the "republish the trusted pad" cadence, so feed
    // frames until the tracker is actually coasting. From there the address must be withheld and
    // the tracker must reach Lost in bounded time instead of re-locking onto a featureless frame.
    std::uint64_t sequence = 3;
    while (sequence < 25 && state.status == PaperStatus::Locked) {
        state = tracker.update(makeUniformDarkFrame(sequence++));
    }
    EXPECT_EQ(state.status, PaperStatus::Degraded);
    EXPECT_FALSE(state.image_to_normalized.has_value()) << "degraded states must not publish an address";

    // max_coast_frames (15) of degraded frames must then expire into Lost; allow a couple extra
    // frames of slack so the assertion is about behaviour, not an exact frame count.
    for (; sequence < 40; ++sequence) {
        state = tracker.update(makeUniformDarkFrame(sequence));
    }
    EXPECT_EQ(state.status, PaperStatus::Lost);
    EXPECT_FALSE(state.image_to_normalized.has_value());
}

TEST(PaperTrackerTest, FixedCornersOverrideDetection) {
    SyntheticSceneSpec spec;
    spec.frame_count = 2;
    SyntheticFrameSource source(spec);
    const auto frame = source.next();
    ASSERT_TRUE(frame.has_value());

    PaperTrackerConfig config;
    config.fixed_corners_normalized = Quad{{{0.2F, 0.2F}, {0.8F, 0.2F}, {0.8F, 0.8F}, {0.2F, 0.8F}}};
    PaperTracker tracker(config);
    const auto state = tracker.update(*frame);

    EXPECT_EQ(state.status, PaperStatus::Locked);
    EXPECT_NEAR(state.confidence, 1.0F, 1.0e-5F);
    ASSERT_TRUE(state.image_to_normalized.has_value());
    const auto center = state.image_to_normalized->apply({0.5F * (frame->width - 1), 0.5F * (frame->height - 1)});
    EXPECT_NEAR(center.x, 0.5F, 0.02F);
    EXPECT_NEAR(center.y, 0.5F, 0.02F);
}


FramePacket makeSheetFrame(std::uint64_t sequence, int shift_x, int shift_y, int occluder_size = 0) {
    constexpr int width = 640;
    constexpr int height = 480;
    std::vector<std::byte> pixels(static_cast<std::size_t>(width * height), std::byte{40});
    const auto fill = [&pixels](int x0, int y0, int x1, int y1, std::byte value) {
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                pixels[static_cast<std::size_t>(y * width + x)] = value;
            }
        }
    };
    fill(150 + shift_x, 100 + shift_y, 450 + shift_x, 380 + shift_y, std::byte{220});
    fill(150 + shift_x - 10, 100 + shift_y - 10, 150 + shift_x - 10 + occluder_size,
         100 + shift_y - 10 + occluder_size, std::byte{120});
    return FramePacket::fromVector(sequence, static_cast<std::int64_t>(sequence) * 1'000'000, width, height,
                                   PixelFormat::Gray8, std::move(pixels));
}

PaperTracker makeCalibratedTracker() {
    PaperTrackerConfig config;
    config.calibrated_corners_normalized = Quad{{{156.0F / 639.0F, 94.0F / 479.0F},
                                                 {444.0F / 639.0F, 106.0F / 479.0F},
                                                 {455.0F / 639.0F, 374.0F / 479.0F},
                                                 {145.0F / 639.0F, 386.0F / 479.0F}}};
    config.max_coast_frames = 3;
    return PaperTracker(config);
}

const Quad kSheet{{{149.5F, 99.5F}, {449.5F, 99.5F}, {449.5F, 379.5F}, {149.5F, 379.5F}}};

Quad shifted(Quad quad, float dx, float dy) {
    for (auto& corner : quad) {
        corner.x += dx;
        corner.y += dy;
    }
    return quad;
}


TEST(PaperEdgeTrackingTest, RefinesRoughCalibrationAndFollowsMotion) {
    auto tracker = makeCalibratedTracker();
    auto state = tracker.update(makeSheetFrame(0, 0, 0));
    ASSERT_EQ(state.status, PaperStatus::Locked);
    expectCornersNear(state.corners_image, kSheet, 2.0F);
    for (int step = 1; step <= 10; ++step) {
        state = tracker.update(makeSheetFrame(static_cast<std::uint64_t>(step), 5 * step, 3 * step));
    }
    ASSERT_EQ(state.status, PaperStatus::Locked);
    expectCornersNear(state.corners_image, shifted(kSheet, 50.0F, 30.0F), 2.0F);
}

TEST(PaperEdgeTrackingTest, RecoversOccludedCornerFromVisibleEdges) {
    auto tracker = makeCalibratedTracker();
    (void)tracker.update(makeSheetFrame(0, 0, 0));
    const auto state = tracker.update(makeSheetFrame(1, 4, 2, 90));
    ASSERT_EQ(state.status, PaperStatus::Locked);
    expectCornersNear(state.corners_image, shifted(kSheet, 4.0F, 2.0F), 2.0F);
}

TEST(PaperEdgeTrackingTest, DegradesThenLosesWithoutEvidenceAndReacquires) {
    auto tracker = makeCalibratedTracker();
    (void)tracker.update(makeSheetFrame(0, 0, 0));
    for (std::uint64_t i = 1; i <= 3; ++i) {
        const auto degraded = tracker.update(makeUniformDarkFrame(i));
        EXPECT_EQ(degraded.status, PaperStatus::Degraded);
        EXPECT_FALSE(degraded.image_to_normalized.has_value());
    }
    const auto lost = tracker.update(makeUniformDarkFrame(4));
    EXPECT_EQ(lost.status, PaperStatus::Lost);
    EXPECT_FALSE(lost.image_to_normalized.has_value());
    const auto reacquired = tracker.update(makeSheetFrame(5, 0, 0));
    EXPECT_EQ(reacquired.status, PaperStatus::Locked);
    EXPECT_TRUE(reacquired.image_to_normalized.has_value());
}

TEST(PaperPageDiffIntegrationTest, SheetMotionDuringTrackingGapDoesNotCommitAfterVerifiedReacquisition) {
    auto tracker = makeCalibratedTracker();
    PageDiffConfig diff_config;
    diff_config.rectified_width = 320;
    diff_config.rectified_height = 452;
    diff_config.init_stable_frames = 2;
    diff_config.settle_frames = 3;
    diff_config.min_component_pixels = 20;
    diff_config.merge_dilation_px = 8;
    PageDiffEngine engine(diff_config);
    std::uint64_t sequence = 1;

    for (int i = 0; i < 3; ++i) {
        const auto frame = makeSheetFrame(sequence++, 0, 0);
        const auto paper = tracker.update(frame);
        ASSERT_EQ(paper.status, PaperStatus::Locked);
        ASSERT_TRUE(paper.image_to_normalized.has_value());
        const auto update = engine.update(frame, paper);
        EXPECT_TRUE(update.events.empty());
    }

    for (int i = 0; i < 2; ++i) {
        const auto frame = makeUniformDarkFrame(sequence++);
        const auto paper = tracker.update(frame);
        EXPECT_EQ(paper.status, PaperStatus::Degraded);
        EXPECT_FALSE(paper.image_to_normalized.has_value());
        const auto update = engine.update(frame, paper);
        EXPECT_EQ(update.state, PageActionState::PageMoved);
        EXPECT_TRUE(update.events.empty());
    }

    bool reacquired = false;
    for (int i = 0; i < 8; ++i) {
        const auto frame = makeSheetFrame(sequence++, 8, 5);
        const auto paper = tracker.update(frame);
        reacquired = reacquired || (paper.status == PaperStatus::Locked && paper.image_to_normalized.has_value());
        const auto update = engine.update(frame, paper);
        EXPECT_TRUE(update.events.empty());
    }
    EXPECT_TRUE(reacquired);
}

// Draws a light sheet on a dark background with the requested corners.
FramePacket makeSyntheticSheet(std::uint64_t sequence, const Quad& corners_px) {
    constexpr int width = 640;
    constexpr int height = 480;
    std::vector<std::byte> pixels(static_cast<std::size_t>(width) * static_cast<std::size_t>(height),
                                  std::byte{38});
    const auto inside = [&corners_px](float x, float y) {
        int positive = 0;
        int negative = 0;
        for (std::size_t i = 0; i < corners_px.size(); ++i) {
            const Point2f& a = corners_px[i];
            const Point2f& b = corners_px[(i + 1) % corners_px.size()];
            const float side = (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
            positive += side > 0.0F ? 1 : 0;
            negative += side < 0.0F ? 1 : 0;
        }
        return positive == 0 || negative == 0;
    };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (inside(static_cast<float>(x), static_cast<float>(y))) {
                pixels[static_cast<std::size_t>(y * width + x)] = std::byte{232};
            }
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333, width,
                                   height, PixelFormat::Gray8, std::move(pixels));
}

Quad rotateAbout(const Quad& quad, float degrees, float cx, float cy) {
    const float radians = degrees * 3.14159265358979323846F / 180.0F;
    const float cosine = std::cos(radians);
    const float sine = std::sin(radians);
    Quad rotated{};
    for (std::size_t i = 0; i < quad.size(); ++i) {
        const float x = quad[i].x - cx;
        const float y = quad[i].y - cy;
        rotated[i] = {cx + x * cosine - y * sine, cy + x * sine + y * cosine};
    }
    return rotated;
}

// Maps every physical corner through the homography and measures how far the
// result lands from *some* unit-square corner. Reference corners are matched by
// value rather than by index, so this checks that the spatial address is right
// without assuming the tracker emits corners in the order we typed them.
float worstNormalizedError(const Homography& homography, const Quad& corners) {
    const Quad unit{{{0.0F, 0.0F}, {1.0F, 0.0F}, {1.0F, 1.0F}, {0.0F, 1.0F}}};
    float worst = 0.0F;
    for (const auto& corner : corners) {
        const Point2f mapped = homography.apply(corner);
        float nearest = std::numeric_limits<float>::max();
        for (const auto& expected : unit) {
            nearest = std::min(nearest, std::hypot(mapped.x - expected.x, mapped.y - expected.y));
        }
        worst = std::max(worst, nearest);
    }
    return worst;
}


TEST(PaperTrackerTest, RotatedSheetKeepsTopLeftAtThePhysicalTopLeft) {
    // Corner identity is TEMPORAL by contract (see core/corner_ordering.hpp and AGENTS.md): a
    // single frame of a square-ish sheet turned past ~45 degrees cannot tell you which corner is
    // the physical top-left, because the "topmost-leftmost" anchor is genuinely ambiguous there.
    // What must hold is that once the tracker has seen an upright frame, that identity survives
    // the sheet being turned - which is the whole point of #1 (a ~45 degree roll previously
    // produced a mirrored/rotated address with no error).
    //
    // The 300x220 sheet stays fully inside 640x480 at every angle, so clipping cannot mask the
    // result. rotateAbout preserves index correspondence, so rotated[0] is always the physical
    // top-left and rotated[2] the physical bottom-right.
    const Quad upright{{{170.0F, 125.0F}, {470.0F, 125.0F}, {470.0F, 345.0F}, {170.0F, 345.0F}}};
    PaperTrackerConfig config;
    config.consecutive_detections_required = 1;
    PaperTracker tracker(config);

    // Seed identity from an upright frame.
    {
        const auto seeded = tracker.update(makeSyntheticSheet(0, upright));
        ASSERT_TRUE(seeded.image_to_normalized.has_value());
        const Point2f origin = seeded.image_to_normalized->apply(upright[0]);
        EXPECT_NEAR(origin.x, 0.0F, 0.06F);
        EXPECT_NEAR(origin.y, 0.0F, 0.06F);
    }

    std::uint64_t sequence = 1;
    for (const float degrees : {15.0F, 30.0F, 45.0F, 60.0F, 90.0F, 135.0F, 180.0F}) {
        const Quad rotated = rotateAbout(upright, degrees, 320.0F, 235.0F);
        const auto state = tracker.update(makeSyntheticSheet(sequence++, rotated));
        ASSERT_TRUE(state.image_to_normalized.has_value()) << "degrees=" << degrees;
        const Point2f top_left = state.image_to_normalized->apply(rotated[0]);
        const Point2f bottom_right = state.image_to_normalized->apply(rotated[2]);
        EXPECT_NEAR(top_left.x, 0.0F, 0.06F) << "degrees=" << degrees << " top-left x";
        EXPECT_NEAR(top_left.y, 0.0F, 0.06F) << "degrees=" << degrees << " top-left y";
        EXPECT_NEAR(bottom_right.x, 1.0F, 0.06F) << "degrees=" << degrees << " bottom-right x";
        EXPECT_NEAR(bottom_right.y, 1.0F, 0.06F) << "degrees=" << degrees << " bottom-right y";
    }
}

TEST(PaperTrackerTest, CornerOrderStaysContinuousAcrossGradualRotation) {
    PaperTrackerConfig config;
    config.consecutive_detections_required = 1;
    PaperTracker tracker(config);
    const Quad upright{{{170.0F, 125.0F}, {470.0F, 125.0F}, {470.0F, 345.0F}, {170.0F, 345.0F}}};

    Quad previous = upright;
    for (int step = 0; step <= 12; ++step) {
        const Quad rotated = rotateAbout(upright, static_cast<float>(step) * 10.0F, 320.0F, 240.0F);
        const auto state = tracker.update(makeSyntheticSheet(static_cast<std::uint64_t>(step), rotated));
        ASSERT_TRUE(state.image_to_normalized.has_value()) << "step " << step;
        EXPECT_GT(drawremake::quadSignedArea(state.corners_image), 0.0) << "step " << step;
        for (std::size_t corner = 0; corner < 4; ++corner) {
            const float drift = std::hypot(state.corners_image[corner].x - previous[corner].x,
                                           state.corners_image[corner].y - previous[corner].y);
            EXPECT_LT(drift, 60.0F) << "step " << step << " corner " << corner;
        }
        EXPECT_LT(worstNormalizedError(*state.image_to_normalized, rotated), 0.10F) << "step " << step;
        previous = state.corners_image;
    }
}

TEST(PaperTrackerTest, CalibratedModeLocksTheOperatorOrientation) {
    // Calibration states TL..BL explicitly; the refined quad must keep that orientation.
    const Quad calibrated{{{100.0F, 60.0F}, {520.0F, 90.0F}, {540.0F, 420.0F}, {80.0F, 400.0F}}};
    PaperTrackerConfig config;
    config.calibrated_corners_normalized = Quad{{{calibrated[0].x / 639.0F, calibrated[0].y / 479.0F},
                                                 {calibrated[1].x / 639.0F, calibrated[1].y / 479.0F},
                                                 {calibrated[2].x / 639.0F, calibrated[2].y / 479.0F},
                                                 {calibrated[3].x / 639.0F, calibrated[3].y / 479.0F}}};
    PaperTracker tracker(config);

    auto state = tracker.update(makeSyntheticSheet(0, calibrated));
    ASSERT_EQ(state.status, PaperStatus::Locked);
    for (int step = 1; step <= 5; ++step) {
        state = tracker.update(makeSyntheticSheet(static_cast<std::uint64_t>(step), calibrated));
        ASSERT_EQ(state.status, PaperStatus::Locked) << "step " << step;
        const Point2f top_left = state.image_to_normalized->apply(state.corners_image[0]);
        EXPECT_LT(std::hypot(top_left.x, top_left.y), 0.05F) << "step " << step;
    }
}
// --- close-up framing (review item: automatic detection disappeared when the sheet filled
// the frame) ---------------------------------------------------------------------------------
//
// A sheet framed against the edges of the picture is the normal way to film a page. It must
// still yield a homography, while a segmentation failure that produces the frame outline
// itself must not.

TEST(PaperTrackerTest, SheetFillingTheFrameStillProducesAHomography) {
    // Corners at (7,10)-(632,469) cover 93.4% of a 640x480 frame with all four corners visible.
    const Quad tight{{{7.0F, 10.0F}, {632.0F, 10.0F}, {632.0F, 469.0F}, {7.0F, 469.0F}}};
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 6; ++sequence) {
        state = tracker.update(makeSyntheticSheet(sequence, tight));
    }
    ASSERT_TRUE(state.image_to_normalized.has_value()) << "a tightly framed sheet must still be tracked";
    EXPECT_EQ(state.status, PaperStatus::Locked);
    const Point2f origin = state.image_to_normalized->apply(tight[0]);
    EXPECT_NEAR(origin.x, 0.0F, 0.06F);
    EXPECT_NEAR(origin.y, 0.0F, 0.06F);
}

TEST(PaperTrackerTest, ContourMatchingTheFrameOutlineIsRejected) {
    // The thresholded mask covers the whole image, which is what segmenting a featureless frame
    // produces. Accepting the frame border as a corner quad is what let a lost tracker re-lock
    // onto nothing; it must stay rejected even though it is a perfect quadrilateral.
    const Quad whole{{{0.0F, 0.0F}, {639.0F, 0.0F}, {639.0F, 479.0F}, {0.0F, 479.0F}}};
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeSyntheticSheet(sequence, whole));
    }
    EXPECT_FALSE(state.image_to_normalized.has_value()) << "the frame outline is not a sheet";
    EXPECT_EQ(state.status, PaperStatus::Lost);
}

// --- edge tracking must actually follow motion (review item: a corner is silently re-labelled
// when the notebook is turned between two full detections) ----------------------------------

TEST(PaperTrackerTest, FollowsRotationBetweenDetectionsInsteadOfFreezing) {
    // A near-square sheet rotated 10 degrees per frame. Before this was fixed the published quad
    // stayed frozen for the whole detection interval - the error reached half the sheet (~212 px
    // on a 440 px side) while the state still reported `locked` with confidence 1.0.
    PaperTrackerConfig config;
    config.consecutive_detections_required = 3;
    config.detection_interval_frames = 5;
    PaperTracker tracker(config);

    // The fixture frames are 640x480, so the sheet has to survive rotation inside it: a 300x220
    // sheet centred at (320,235) has a half-diagonal of ~186 px, comfortably within 240 px.
    const Quad upright{{{170.0F, 125.0F}, {470.0F, 125.0F}, {470.0F, 345.0F}, {170.0F, 345.0F}}};

    std::uint64_t sequence = 0;
    const Quad start = rotateAbout(upright, -30.0F, 320.0F, 235.0F);
    for (int step = 0; step < 10; ++step) {
        (void)tracker.update(makeSyntheticSheet(sequence++, start));
    }

    for (int step = 1; step <= 12; ++step) {
        const Quad truth = rotateAbout(upright, -30.0F + 10.0F * static_cast<float>(step), 320.0F, 235.0F);
        const auto state = tracker.update(makeSyntheticSheet(sequence++, truth));
        ASSERT_TRUE(state.image_to_normalized.has_value()) << "step " << step;
        // Published corners must keep up with the sheet, frame by frame.
        for (std::size_t corner = 0; corner < 4; ++corner) {
            const float error = std::hypot(state.corners_image[corner].x - truth[corner].x,
                                           state.corners_image[corner].y - truth[corner].y);
            EXPECT_LT(error, 25.0F) << "step " << step << " corner " << corner;
        }
    }
}

TEST(PaperTrackerTest, CornerIdentitySurvivesTurningTheNotebook) {
    // Corner identity is anchored on the quad from the last FULL detection. On a square sheet a
    // rotation of more than ~45 degrees since that reference makes the neighbouring corner the
    // nearest one, which used to permute TL/TR/BR/BL and silently rotate every exported address.
    // Sweeping several whole detection intervals covers the phases where that ambiguity lands.
    // The fixture frames are 640x480, so the sheet has to survive rotation inside it: a 300x220
    // sheet centred at (320,235) has a half-diagonal of ~186 px, comfortably within 240 px.
    const Quad upright{{{170.0F, 125.0F}, {470.0F, 125.0F}, {470.0F, 345.0F}, {170.0F, 345.0F}}};

    for (int phase = 0; phase <= 5; ++phase) {
        PaperTrackerConfig config;
        config.consecutive_detections_required = 3;
        config.detection_interval_frames = 5;
        PaperTracker tracker(config);
        std::uint64_t sequence = 0;

        const Quad start = rotateAbout(upright, -30.0F, 320.0F, 235.0F);
        for (int index = 0; index < 10 + phase; ++index) {
            (void)tracker.update(makeSyntheticSheet(sequence++, start));
        }

        for (int step = 1; step <= 12; ++step) {
            const Quad truth = rotateAbout(upright, -30.0F + 10.0F * static_cast<float>(step), 320.0F, 235.0F);
            const auto state = tracker.update(makeSyntheticSheet(sequence++, truth));
            ASSERT_TRUE(state.image_to_normalized.has_value()) << "phase " << phase << " step " << step;
            // rotateAbout keeps index correspondence, so corner i of `truth` IS physical corner i.
            // Match by value and require the published corner to be nearest its own physical one.
            for (std::size_t corner = 0; corner < 4; ++corner) {
                std::size_t nearest = 0;
                float best = std::numeric_limits<float>::max();
                for (std::size_t candidate = 0; candidate < 4; ++candidate) {
                    const float distance =
                        std::hypot(state.corners_image[corner].x - truth[candidate].x,
                                   state.corners_image[corner].y - truth[candidate].y);
                    if (distance < best) {
                        best = distance;
                        nearest = candidate;
                    }
                }
                EXPECT_EQ(nearest, corner) << "phase " << phase << " step " << step << " corner " << corner
                                           << " was labelled " << nearest;
            }
        }
    }
}

}  // namespace
