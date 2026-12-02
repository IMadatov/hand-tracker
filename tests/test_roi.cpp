#include "ht/roi.hpp"

#include <array>
#include <cmath>

#include <gtest/gtest.h>

#include "ht/geometry.hpp"
#include "ht/palm_decode.hpp"

using ht::DefaultLandmarkRoiOptions;
using ht::DefaultPalmRoiOptions;
using ht::LandmarkRoiOptions;
using ht::NormalizeRadians;
using ht::PalmDetection;
using ht::PalmRoiOptions;
using ht::Point2;
using ht::Rect;
using ht::RoiFromLandmarks;
using ht::RoiFromPalm;
using ht::RotatedRect;
using ht::WeightedLandmark;

namespace {
constexpr float kPi = 3.14159265358979323846f;

std::array<Point2, 21> ParkedLandmarks(Point2 parked) {
  std::array<Point2, 21> lm;
  lm.fill(parked);
  return lm;
}

}  // namespace

TEST(Roi, NormalizeRadiansWrapsAtBoundaries) {
  EXPECT_NEAR(NormalizeRadians(kPi), -kPi, 1e-6f);
  EXPECT_NEAR(NormalizeRadians(-kPi), -kPi, 1e-6f);
  EXPECT_NEAR(NormalizeRadians(kPi + 0.1f), -kPi + 0.1f, 1e-5f);
  EXPECT_NEAR(NormalizeRadians(-kPi - 0.1f), kPi - 0.1f, 1e-5f);
  EXPECT_NEAR(NormalizeRadians(4.0f * kPi + 0.2f), 0.2f, 1e-4f);
  EXPECT_NEAR(NormalizeRadians(0.0f), 0.0f, 1e-6f);
}

TEST(Roi, VerticalHandGivesZeroRotation) {
  PalmDetection d{};
  d.box = Rect{0.3f, 0.2f, 0.4f, 0.4f};
  d.keypoints[0] = Point2{0.5f, 0.7f};  // wrist center
  d.keypoints[2] = Point2{0.5f, 0.3f};  // middle finger MCP
  d.score = 1.0f;

  const PalmRoiOptions o = DefaultPalmRoiOptions();
  const RotatedRect roi = RoiFromPalm(d, /*aspect=*/1.0f, o);
  EXPECT_NEAR(roi.rotation_rad, 0.0f, 1e-3f);
}

TEST(Roi, RotatingInputRotatesRoi) {
  auto rotate90 = [](Point2 p) {
    const float dx = p.x - 0.5f;
    const float dy = p.y - 0.5f;
    return Point2{0.5f - dy, 0.5f + dx};
  };

  std::array<Point2, 21> lm = ParkedLandmarks(Point2{0.4f, 0.5f});
  lm[0] = Point2{0.4f, 0.7f};   // wrist
  lm[5] = Point2{0.4f, 0.3f};   // index MCP
  lm[9] = Point2{0.4f, 0.3f};   // middle MCP
  lm[13] = Point2{0.4f, 0.3f};  // ring MCP
  lm[1] = Point2{0.2f, 0.4f};
  lm[2] = Point2{0.6f, 0.4f};
  lm[3] = Point2{0.2f, 0.6f};
  lm[6] = Point2{0.6f, 0.6f};
  lm[10] = Point2{0.2f, 0.5f};
  lm[14] = Point2{0.6f, 0.5f};
  lm[17] = Point2{0.3f, 0.5f};
  lm[18] = Point2{0.5f, 0.5f};

  std::array<Point2, 21> lm_rotated;
  for (std::size_t i = 0; i < lm.size(); ++i) {
    lm_rotated[i] = rotate90(lm[i]);
  }

  const LandmarkRoiOptions o = DefaultLandmarkRoiOptions();
  const RotatedRect base = RoiFromLandmarks(lm, /*aspect=*/1.0f, o);
  const RotatedRect rotated = RoiFromLandmarks(lm_rotated, /*aspect=*/1.0f, o);

  ASSERT_NEAR(base.rotation_rad, 0.0f, 1e-3f);
  EXPECT_NEAR(rotated.rotation_rad, kPi / 2.0f, 1e-3f);

  const Point2 expected_center = rotate90(base.center);
  EXPECT_NEAR(rotated.center.x, expected_center.x, 1e-3f);
  EXPECT_NEAR(rotated.center.y, expected_center.y, 1e-3f);

  EXPECT_NEAR(rotated.w, base.w, 1e-3f);
  EXPECT_NEAR(rotated.h, base.h, 1e-3f);
}

TEST(Roi, RoiIsSquareInPixelsWhenSquareLongSet) {
  PalmDetection d{};
  d.box = Rect{0.3f, 0.35f, 0.4f, 0.1f};  // deliberately non-square box
  d.keypoints[0] = Point2{0.5f, 0.6f};
  d.keypoints[2] = Point2{0.5f, 0.4f};
  d.score = 1.0f;

  const PalmRoiOptions o = DefaultPalmRoiOptions();
  const RotatedRect roi = RoiFromPalm(d, 16.0f / 9.0f, o);
  EXPECT_NEAR(roi.h / roi.w, 16.0f / 9.0f, 1e-4f);
}

TEST(Roi, ExpansionMatchesConfiguredScale) {
  std::array<Point2, 21> lm = ParkedLandmarks(Point2{0.4f, 0.3f});
  lm[0] = Point2{0.4f, 0.4f};   // wrist
  lm[5] = Point2{0.4f, 0.2f};   // index MCP
  lm[9] = Point2{0.4f, 0.2f};   // middle MCP
  lm[13] = Point2{0.4f, 0.2f};  // ring MCP
  lm[1] = Point2{0.3f, 0.2f};
  lm[2] = Point2{0.5f, 0.2f};
  lm[3] = Point2{0.3f, 0.4f};
  lm[6] = Point2{0.5f, 0.4f};
  lm[10] = Point2{0.3f, 0.3f};
  lm[14] = Point2{0.5f, 0.3f};
  lm[17] = Point2{0.35f, 0.3f};
  lm[18] = Point2{0.45f, 0.3f};

  const LandmarkRoiOptions o = DefaultLandmarkRoiOptions();
  const RotatedRect roi = RoiFromLandmarks(lm, /*aspect=*/1.0f, o);

  EXPECT_NEAR(roi.rotation_rad, 0.0f, 1e-3f);
  EXPECT_NEAR(roi.center.x, 0.4f, 1e-4f);
  EXPECT_NEAR(roi.center.y, 0.28f, 1e-4f);
  EXPECT_NEAR(roi.w, 0.4f, 1e-4f);
  EXPECT_NEAR(roi.h, 0.4f, 1e-4f);
}

TEST(Roi, PalmAndLandmarkOptionsDifferAndBothApply) {
  PalmDetection d{};
  d.box = Rect{0.3f, 0.3f, 0.2f, 0.2f};
  d.keypoints[0] = Point2{0.5f, 0.7f};
  d.keypoints[2] = Point2{0.5f, 0.3f};
  d.score = 1.0f;

  std::array<Point2, 21> lm = ParkedLandmarks(Point2{0.4f, 0.4f});
  lm[0] = Point2{0.5f, 0.7f};
  lm[5] = Point2{0.5f, 0.3f};
  lm[9] = Point2{0.5f, 0.3f};
  lm[13] = Point2{0.5f, 0.3f};
  lm[1] = Point2{0.3f, 0.3f};
  lm[2] = Point2{0.5f, 0.3f};
  lm[3] = Point2{0.3f, 0.5f};
  lm[6] = Point2{0.5f, 0.5f};
  lm[10] = Point2{0.3f, 0.4f};
  lm[14] = Point2{0.5f, 0.4f};
  lm[17] = Point2{0.35f, 0.4f};
  lm[18] = Point2{0.45f, 0.4f};

  const RotatedRect palm_roi =
      RoiFromPalm(d, /*aspect=*/1.0f, DefaultPalmRoiOptions());
  const RotatedRect lm_roi =
      RoiFromLandmarks(lm, /*aspect=*/1.0f, DefaultLandmarkRoiOptions());

  EXPECT_NEAR(palm_roi.center.x, 0.4f, 1e-4f);
  EXPECT_NEAR(palm_roi.center.y, 0.3f, 1e-4f);
  EXPECT_NEAR(palm_roi.w, 0.52f, 1e-4f);
  EXPECT_NEAR(palm_roi.h, 0.52f, 1e-4f);
  EXPECT_NEAR(palm_roi.rotation_rad, 0.0f, 1e-4f);

  EXPECT_NEAR(lm_roi.center.x, 0.4f, 1e-4f);
  EXPECT_NEAR(lm_roi.center.y, 0.46f, 1e-4f);
  EXPECT_NEAR(lm_roi.w, 0.8f, 1e-4f);
  EXPECT_NEAR(lm_roi.h, 0.8f, 1e-4f);
  EXPECT_NEAR(lm_roi.rotation_rad, 0.0f, 1e-4f);

  EXPECT_NE(palm_roi.w, lm_roi.w);
  EXPECT_NE(palm_roi.h, lm_roi.h);
  EXPECT_NE(palm_roi.center.y, lm_roi.center.y);
}

TEST(Roi, NestedWeightingIsNotFlatThirds) {
  std::array<Point2, 21> lm = ParkedLandmarks(Point2{0.4f, 0.5f});
  lm[0] = Point2{0.5f, 1.0f};
  lm[5] = Point2{0.3f, 0.0f};
  lm[13] = Point2{0.3f, 0.0f};
  lm[9] = Point2{0.3f, 0.9f};
  lm[1] = Point2{0.0f, 0.0f};
  lm[2] = Point2{0.6f, 0.0f};
  lm[3] = Point2{0.0f, 1.0f};
  lm[6] = Point2{0.6f, 1.0f};
  lm[10] = Point2{0.0f, 0.5f};
  lm[14] = Point2{0.6f, 0.5f};
  lm[17] = Point2{0.1f, 0.5f};
  lm[18] = Point2{0.5f, 0.5f};

  const LandmarkRoiOptions o = DefaultLandmarkRoiOptions();
  const RotatedRect roi = RoiFromLandmarks(lm, /*aspect=*/1.0f, o);

  const float expected_nested_rotation = -0.348771f;
  const float expected_flat_rotation = -0.278300f;
  EXPECT_NEAR(roi.rotation_rad, expected_nested_rotation, 1e-3f);
  EXPECT_GT(std::fabs(roi.rotation_rad - expected_flat_rotation), 0.01f);
}

TEST(Roi, BoundingBoxExcludesFingertips) {
  std::array<Point2, 21> lm = ParkedLandmarks(Point2{0.4f, 0.3f});
  lm[0] = Point2{0.4f, 0.4f};
  lm[5] = Point2{0.4f, 0.2f};
  lm[9] = Point2{0.4f, 0.2f};
  lm[13] = Point2{0.4f, 0.2f};
  lm[1] = Point2{0.3f, 0.2f};
  lm[2] = Point2{0.5f, 0.2f};
  lm[3] = Point2{0.3f, 0.4f};
  lm[6] = Point2{0.5f, 0.4f};
  lm[10] = Point2{0.3f, 0.3f};
  lm[14] = Point2{0.5f, 0.3f};
  lm[17] = Point2{0.35f, 0.3f};
  lm[18] = Point2{0.45f, 0.3f};
  // Fingertips placed far outside [0.3, 0.5] x [0.2, 0.4].
  lm[4] = Point2{-5.0f, -5.0f};
  lm[8] = Point2{5.0f, -5.0f};
  lm[12] = Point2{-5.0f, 5.0f};
  lm[16] = Point2{5.0f, 5.0f};
  lm[20] = Point2{10.0f, 10.0f};

  const LandmarkRoiOptions o = DefaultLandmarkRoiOptions();
  const RotatedRect roi = RoiFromLandmarks(lm, /*aspect=*/1.0f, o);

  EXPECT_NEAR(roi.w, 0.4f, 1e-3f);
  EXPECT_NEAR(roi.h, 0.4f, 1e-3f);
  EXPECT_NEAR(roi.center.x, 0.4f, 1e-3f);
  EXPECT_NEAR(roi.center.y, 0.28f, 1e-3f);
}

TEST(Roi, AspectFactorChangesRotation) {
  PalmDetection d{};
  d.box = Rect{0.2f, 0.3f, 0.3f, 0.3f};
  d.keypoints[0] = Point2{0.5f, 0.6f};
  d.keypoints[2] = Point2{0.3f, 0.4f};
  d.score = 1.0f;

  const PalmRoiOptions o = DefaultPalmRoiOptions();
  const RotatedRect roi_square = RoiFromPalm(d, 1.0f, o);
  const RotatedRect roi_wide = RoiFromPalm(d, 16.0f / 9.0f, o);

  EXPECT_NEAR(roi_square.rotation_rad, -kPi / 4.0f, 1e-3f);
  EXPECT_NEAR(roi_wide.rotation_rad, -1.058407f, 1e-3f);
  EXPECT_GT(std::fabs(roi_square.rotation_rad - roi_wide.rotation_rad), 0.1f);
}

TEST(Roi, RoiFromPalmUsesDetectionBoxNotKeypointHull) {
  PalmDetection d{};
  d.box = Rect{0.4f, 0.4f, 0.1f, 0.1f};  // center (0.45, 0.45)
  d.keypoints[0] = Point2{0.9f, 0.9f};   // wrist, far from the box
  d.keypoints[2] = Point2{0.9f, 0.7f};   // MCP, same x as wrist -> dx == 0
  d.score = 1.0f;

  const PalmRoiOptions o = DefaultPalmRoiOptions();
  const RotatedRect roi = RoiFromPalm(d, /*aspect=*/1.0f, o);

  EXPECT_NEAR(roi.center.x, 0.45f, 1e-3f);
  EXPECT_NEAR(roi.center.y, 0.4f, 1e-3f);
  EXPECT_NEAR(roi.w, 0.26f, 1e-3f);
  EXPECT_NEAR(roi.h, 0.26f, 1e-3f);
}

TEST(Roi, LandmarkAspectFactorChangesRotation) {
  std::array<Point2, 21> lm = ParkedLandmarks(Point2{0.4f, 0.5f});
  lm[0] = Point2{0.5f, 0.6f};
  lm[5] = Point2{0.3f, 0.4f};
  lm[9] = Point2{0.3f, 0.4f};
  lm[13] = Point2{0.3f, 0.4f};
  lm[1] = Point2{0.25f, 0.35f};
  lm[2] = Point2{0.55f, 0.35f};
  lm[3] = Point2{0.25f, 0.65f};
  lm[6] = Point2{0.55f, 0.65f};
  lm[10] = Point2{0.3f, 0.5f};
  lm[14] = Point2{0.5f, 0.5f};
  lm[17] = Point2{0.35f, 0.5f};
  lm[18] = Point2{0.45f, 0.5f};

  const LandmarkRoiOptions o = DefaultLandmarkRoiOptions();
  const RotatedRect roi_square = RoiFromLandmarks(lm, 1.0f, o);
  const RotatedRect roi_wide = RoiFromLandmarks(lm, 16.0f / 9.0f, o);

  EXPECT_NEAR(roi_square.rotation_rad, -kPi / 4.0f, 1e-3f);
  EXPECT_NEAR(roi_wide.rotation_rad, -1.058407f, 1e-3f);
  EXPECT_GT(std::fabs(roi_square.rotation_rad - roi_wide.rotation_rad), 0.1f);
}

TEST(Roi, LandmarkRoiIsSquareInPixelsWhenSquareLongSet) {
  std::array<Point2, 21> lm = ParkedLandmarks(Point2{0.5f, 0.5f});
  lm[0] = Point2{0.5f, 0.55f};
  lm[5] = Point2{0.5f, 0.45f};
  lm[9] = Point2{0.5f, 0.45f};
  lm[13] = Point2{0.5f, 0.45f};
  lm[1] = Point2{0.3f, 0.45f};
  lm[2] = Point2{0.7f, 0.45f};
  lm[3] = Point2{0.3f, 0.55f};
  lm[6] = Point2{0.7f, 0.55f};
  lm[10] = Point2{0.4f, 0.5f};
  lm[14] = Point2{0.6f, 0.5f};
  lm[17] = Point2{0.45f, 0.5f};
  lm[18] = Point2{0.55f, 0.5f};

  const LandmarkRoiOptions o = DefaultLandmarkRoiOptions();
  const float aspect = 16.0f / 9.0f;
  const RotatedRect roi = RoiFromLandmarks(lm, aspect, o);
  EXPECT_NEAR(roi.h / roi.w, aspect, 1e-4f);
}
