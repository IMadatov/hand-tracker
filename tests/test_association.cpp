#include "ht/association.hpp"

#include <cmath>

#include <gtest/gtest.h>

#include "ht/geometry.hpp"
#include "ht/hand_observation.hpp"
#include "ht/palm_decode.hpp"

namespace ht {
namespace {

constexpr float kPi = 3.14159265358979323846f;

PalmDetection MakeDetection(float x, float y, float w, float h) {
  PalmDetection d{};
  d.box = Rect{x, y, w, h};
  d.score = 1.0f;
  for (auto& kp : d.keypoints) {
    kp = Point2{x + w / 2.0f, y + h / 2.0f};
  }
  return d;
}

TrackSlot MakeSlot(std::uint32_t id, float cx, float cy, float w, float h,
                   bool active = true,
                   Handedness handedness = Handedness::Unknown,
                   float rotation_rad = 0.0f) {
  TrackSlot s{};
  s.id = id;
  s.roi = RotatedRect{Point2{cx, cy}, w, h, rotation_rad};
  s.handedness = handedness;
  s.active = active;
  return s;
}

TEST(Association, AxisAlignedBoundsSquareRotated45IsSqrt2Larger) {
  RotatedRect square{Point2{0.5f, 0.5f}, 0.2f, 0.2f, kPi / 4.0f};
  Rect bounds = AxisAlignedBounds(square, 1.0f);
  const float expected_side = 0.2f * std::sqrt(2.0f);
  EXPECT_NEAR(bounds.w, expected_side, 1e-4f);
  EXPECT_NEAR(bounds.h, expected_side, 1e-4f);
  EXPECT_NEAR(bounds.x, 0.5f - expected_side / 2.0f, 1e-4f);
  EXPECT_NEAR(bounds.y, 0.5f - expected_side / 2.0f, 1e-4f);
}

TEST(Association, AxisAlignedBoundsNonUnitAspectDiffersFromUnitAspect) {
  RotatedRect r{Point2{0.5f, 0.5f}, 0.3f, 0.2f, kPi / 4.0f};
  Rect bounds_wide = AxisAlignedBounds(r, 16.0f / 9.0f);
  Rect bounds_unit = AxisAlignedBounds(r, 1.0f);
  EXPECT_NE(bounds_wide.w, bounds_unit.w);
  EXPECT_NE(bounds_wide.h, bounds_unit.h);
}

TEST(Association, AxisAlignedBoundsUnrotatedRectIsUnchanged) {
  RotatedRect r{Point2{0.4f, 0.6f}, 0.2f, 0.1f, 0.0f};
  Rect bounds = AxisAlignedBounds(r, 16.0f / 9.0f);
  EXPECT_NEAR(bounds.x, 0.3f, 1e-5f);
  EXPECT_NEAR(bounds.y, 0.55f, 1e-5f);
  EXPECT_NEAR(bounds.w, 0.2f, 1e-5f);
  EXPECT_NEAR(bounds.h, 0.1f, 1e-5f);
}

TEST(Association, DetectionOverlappingTrackedSlotMatchesIt) {
  std::vector<TrackSlot> slots = {MakeSlot(1, 0.5f, 0.5f, 0.3f, 0.3f)};
  PalmDetection d = MakeDetection(0.36f, 0.36f, 0.3f, 0.3f);
  int idx = MatchSlotForDetection(slots, d, /*aspect=*/1.0f, kDefaultAssociationIou);
  EXPECT_EQ(idx, 0);
}

TEST(Association, DisjointDetectionIsUnmatched) {
  std::vector<TrackSlot> slots = {MakeSlot(1, 0.1f, 0.1f, 0.1f, 0.1f)};
  PalmDetection d = MakeDetection(0.8f, 0.8f, 0.1f, 0.1f);
  int idx = MatchSlotForDetection(slots, d, /*aspect=*/1.0f, kDefaultAssociationIou);
  EXPECT_EQ(idx, -1);
}

TEST(Association, TwoHandsKeepTheirOwnSlots) {
  std::vector<TrackSlot> slots = {MakeSlot(1, 0.25f, 0.5f, 0.2f, 0.2f),
                                  MakeSlot(2, 0.75f, 0.5f, 0.2f, 0.2f)};
  std::vector<PalmDetection> dets = {MakeDetection(0.65f, 0.4f, 0.2f, 0.2f),
                                     MakeDetection(0.15f, 0.4f, 0.2f, 0.2f)};
  std::vector<int> result =
      AssignDetectionsToSlots(slots, dets, /*aspect=*/1.0f, kDefaultAssociationIou);
  ASSERT_EQ(result.size(), 2u);
  EXPECT_EQ(result[0], 1);
  EXPECT_EQ(result[1], 0);
}

TEST(Association, CrossingHandsDoNotSwapSlots) {
  std::vector<TrackSlot> slots = {MakeSlot(1, 0.45f, 0.5f, 0.2f, 0.2f),
                                  MakeSlot(2, 0.55f, 0.5f, 0.2f, 0.2f)};
  std::vector<PalmDetection> dets_fwd = {
      MakeDetection(0.46f - 0.1f, 0.5f - 0.1f, 0.2f, 0.2f),
      MakeDetection(0.54f - 0.1f, 0.5f - 0.1f, 0.2f, 0.2f)};

  std::vector<int> result_fwd =
      AssignDetectionsToSlots(slots, dets_fwd, /*aspect=*/1.0f, kDefaultAssociationIou);
  ASSERT_EQ(result_fwd.size(), 2u);
  EXPECT_EQ(result_fwd[0], 0);
  EXPECT_EQ(result_fwd[1], 1);

  std::vector<PalmDetection> dets_rev = {dets_fwd[1], dets_fwd[0]};
  std::vector<int> result_rev =
      AssignDetectionsToSlots(slots, dets_rev, /*aspect=*/1.0f, kDefaultAssociationIou);
  ASSERT_EQ(result_rev.size(), 2u);
  EXPECT_EQ(result_rev[0], 1);
  EXPECT_EQ(result_rev[1], 0);
}

TEST(Association, OneSlotTakesOnlyOneDetection) {
  std::vector<TrackSlot> slots = {MakeSlot(1, 0.5f, 0.5f, 0.3f, 0.3f)};
  std::vector<PalmDetection> dets = {MakeDetection(0.36f, 0.36f, 0.3f, 0.3f),
                                     MakeDetection(0.37f, 0.37f, 0.3f, 0.3f)};
  std::vector<int> result =
      AssignDetectionsToSlots(slots, dets, /*aspect=*/1.0f, kDefaultAssociationIou);
  ASSERT_EQ(result.size(), 2u);
  int matched_count = (result[0] != -1 ? 1 : 0) + (result[1] != -1 ? 1 : 0);
  EXPECT_EQ(matched_count, 1);
  for (int r : result) {
    if (r != -1) EXPECT_EQ(r, 0);
  }
}

TEST(Association, RotatedSlotUsesTheFrameAspectAtBothCallSites) {
  constexpr float kAspect = 16.0f / 9.0f;
  constexpr float kThreshold = 0.35f;
  std::vector<TrackSlot> slots = {
      MakeSlot(1, 0.5f, 0.5f, 0.25f, 0.15f, /*active=*/true,
               Handedness::Unknown, /*rotation_rad=*/kPi / 4.0f)};
  PalmDetection d = MakeDetection(0.58f - 0.11f, 0.5f - 0.11f, 0.22f, 0.22f);
  std::vector<PalmDetection> dets = {d};

  EXPECT_EQ(MatchSlotForDetection(slots, d, kAspect, kThreshold), -1)
      << "at the true 16:9 aspect the rotated hull gives IoU 0.2831, below "
         "the 0.35 threshold";
  EXPECT_EQ(MatchSlotForDetection(slots, d, 1.0f, kThreshold), 0)
      << "at aspect 1 the same rotated hull gives IoU 0.4159, above it";

  std::vector<int> at_aspect =
      AssignDetectionsToSlots(slots, dets, kAspect, kThreshold);
  ASSERT_EQ(at_aspect.size(), 1u);
  EXPECT_EQ(at_aspect[0], -1);

  std::vector<int> at_unit =
      AssignDetectionsToSlots(slots, dets, 1.0f, kThreshold);
  ASSERT_EQ(at_unit.size(), 1u);
  EXPECT_EQ(at_unit[0], 0);
}

TEST(Association, DetectionMatchedToOneSlotIsNotReassignedToAnother) {
  std::vector<TrackSlot> slots = {MakeSlot(1, 0.50f, 0.5f, 0.3f, 0.3f),
                                  MakeSlot(2, 0.52f, 0.5f, 0.3f, 0.3f)};
  std::vector<PalmDetection> dets = {MakeDetection(0.50f - 0.15f, 0.5f - 0.15f, 0.3f, 0.3f),
                                     MakeDetection(0.60f - 0.15f, 0.5f - 0.15f, 0.3f, 0.3f)};
  std::vector<int> result =
      AssignDetectionsToSlots(slots, dets, /*aspect=*/1.0f, kDefaultAssociationIou);
  ASSERT_EQ(result.size(), 2u);
  EXPECT_EQ(result[0], 0);
  EXPECT_EQ(result[1], 1);
}

TEST(Association, SlotMatchedToOneDetectionIsNotReusedByAnother) {
  std::vector<TrackSlot> slots = {MakeSlot(1, 0.52f, 0.5f, 0.2f, 0.2f),
                                  MakeSlot(2, 0.70f, 0.5f, 0.2f, 0.2f)};
  std::vector<PalmDetection> dets = {
      MakeDetection(0.50f - 0.1f, 0.5f - 0.1f, 0.2f, 0.2f),
      MakeDetection(0.60f - 0.1f, 0.5f - 0.1f, 0.2f, 0.2f)};
  std::vector<int> result =
      AssignDetectionsToSlots(slots, dets, /*aspect=*/1.0f, kDefaultAssociationIou);
  ASSERT_EQ(result.size(), 2u);
  EXPECT_EQ(result[0], 0);
  EXPECT_EQ(result[1], 1);
}

TEST(Association, HandednessDisagreementDoesNotBreakSpatialMatch) {
  std::vector<TrackSlot> slots = {
      MakeSlot(1, 0.5f, 0.5f, 0.3f, 0.3f, true, Handedness::Left)};
  PalmDetection d = MakeDetection(0.36f, 0.36f, 0.3f, 0.3f);
  int idx = MatchSlotForDetection(slots, d, /*aspect=*/1.0f, kDefaultAssociationIou);
  EXPECT_EQ(idx, 0);
}

TEST(Association, InactiveSlotsAreNeverMatched) {
  std::vector<TrackSlot> slots = {
      MakeSlot(1, 0.5f, 0.5f, 0.3f, 0.3f, /*active=*/false)};
  PalmDetection d = MakeDetection(0.36f, 0.36f, 0.3f, 0.3f);
  int idx = MatchSlotForDetection(slots, d, /*aspect=*/1.0f, kDefaultAssociationIou);
  EXPECT_EQ(idx, -1);

  std::vector<PalmDetection> dets = {d};
  std::vector<int> result =
      AssignDetectionsToSlots(slots, dets, /*aspect=*/1.0f, kDefaultAssociationIou);
  ASSERT_EQ(result.size(), 1u);
  EXPECT_EQ(result[0], -1);
}

TEST(Association, TrackIdsAreNeverReused) {
  std::uint32_t a = NextTrackId();
  std::uint32_t b = NextTrackId();
  std::uint32_t c = NextTrackId();
  EXPECT_NE(a, 0u);
  EXPECT_NE(b, 0u);
  EXPECT_NE(c, 0u);
  EXPECT_LT(a, b);
  EXPECT_LT(b, c);
}

}  // namespace
}  // namespace ht
