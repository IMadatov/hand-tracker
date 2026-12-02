#include "ht/hand_tracker_onnx.hpp"

#include <algorithm>
#include <cstdint>
#include <set>
#include <vector>

#include <gtest/gtest.h>

#include "fixture_image.hpp"
#include "ht/hand_observation.hpp"
#include "ht/hand_tracker.hpp"

using ht::Handedness;
using ht::HandObservation;
using ht::HandTrackerOnnx;
using ht::TimingStage;
using ht_test::BlackLike;
using ht_test::DefaultTestConfig;
using ht_test::LoadRawFixture;
using ht_test::MirrorX;
using ht_test::OwnedImage;
using ht_test::RecordingTimingSink;
using ht_test::ShiftX;
using ht_test::SideBySide;

namespace {

constexpr int kHalfW = 640;
constexpr int kHalfH = 480;

float MeanX(const HandObservation& o) {
  float sum = 0.0f;
  for (const auto& p : o.landmarks) sum += p.x;
  return sum / static_cast<float>(o.landmarks.size());
}

bool InLeftHalf(const HandObservation& o) { return MeanX(o) < 0.5f; }

std::set<std::uint32_t> IdsOf(const std::vector<HandObservation>& obs) {
  std::set<std::uint32_t> ids;
  for (const auto& o : obs) ids.insert(o.track_id);
  return ids;
}

const HandObservation& InHalf(const std::vector<HandObservation>& obs,
                              bool left) {
  const HandObservation* found = nullptr;
  int count = 0;
  for (const auto& o : obs) {
    if (InLeftHalf(o) == left) {
      found = &o;
      ++count;
    }
  }
  EXPECT_EQ(count, 1) << "expected exactly one observation in the "
                      << (left ? "left" : "right") << " half, got " << count;
  if (found == nullptr) {
    static const HandObservation kEmpty{};
    return kEmpty;
  }
  return *found;
}

OwnedImage TwoHandComposite(const OwnedImage& f) {
  return SideBySide(f, MirrorX(f));
}

}  // namespace

TEST(HandTrackerTwo, FindsTwoHandsInSideBySideFixture) {
  RecordingTimingSink m;
  const auto f = LoadRawFixture("hand_rgb");
  const auto composite = TwoHandComposite(f);
  ASSERT_EQ(composite.view.width, 2 * kHalfW);
  ASSERT_EQ(composite.view.height, kHalfH);

  HandTrackerOnnx t(DefaultTestConfig(/*max_hands=*/2), &m);
  std::vector<HandObservation> obs;
  t.Process(composite.view, 0, obs);

  ASSERT_EQ(obs.size(), 2u);
  EXPECT_NE(obs[0].track_id, obs[1].track_id);
  EXPECT_NE(obs[0].track_id, 0u);
  EXPECT_NE(obs[1].track_id, 0u);

  EXPECT_NE(InLeftHalf(obs[0]), InLeftHalf(obs[1]))
      << "both observations landed in the same half of the composite";

  for (const auto& o : obs) {
    EXPECT_GT(o.presence, 0.5f);
    EXPECT_NE(o.handedness, Handedness::Unknown);
    for (const auto& p : o.landmarks) {
      EXPECT_GE(p.x, 0.0f);
      EXPECT_LE(p.x, 1.0f);
      EXPECT_GE(p.y, 0.0f);
      EXPECT_LE(p.y, 1.0f);
    }
  }
}

TEST(HandTrackerTwo, TrackIdsAreStableAcrossFrames) {
  RecordingTimingSink m;
  const auto f = LoadRawFixture("hand_rgb");
  const auto composite = TwoHandComposite(f);

  HandTrackerOnnx t(DefaultTestConfig(/*max_hands=*/2), &m);
  std::vector<HandObservation> obs;

  std::set<std::uint32_t> first_ids;
  std::uint32_t left_id = 0, right_id = 0;
  for (int i = 0; i < 5; ++i) {
    t.Process(composite.view, i, obs);
    ASSERT_EQ(obs.size(), 2u) << "lost a track on frame " << i;
    if (i == 0) {
      first_ids = IdsOf(obs);
      left_id = InHalf(obs, /*left=*/true).track_id;
      right_id = InHalf(obs, /*left=*/false).track_id;
      ASSERT_EQ(first_ids.size(), 2u);
    } else {
      EXPECT_EQ(IdsOf(obs), first_ids) << "track id set changed on frame " << i;
      EXPECT_EQ(InHalf(obs, /*left=*/true).track_id, left_id)
          << "left hand's id changed on frame " << i;
      EXPECT_EQ(InHalf(obs, /*left=*/false).track_id, right_id)
          << "right hand's id changed on frame " << i;
    }
  }

  EXPECT_EQ(m.Get(TimingStage::PalmDetect).calls, 1u);
}

TEST(HandTrackerTwo, LandmarkRunsOncePerTrackedHand) {
  RecordingTimingSink m;
  const auto f = LoadRawFixture("hand_rgb");
  const auto composite = TwoHandComposite(f);

  HandTrackerOnnx t(DefaultTestConfig(/*max_hands=*/2), &m);
  std::vector<HandObservation> obs;
  for (int i = 0; i < 5; ++i) {
    t.Process(composite.view, i, obs);
    ASSERT_EQ(obs.size(), 2u) << "lost a track on frame " << i;
  }
  EXPECT_EQ(m.Get(TimingStage::Landmark).calls, 10u);
  EXPECT_EQ(m.Get(TimingStage::PalmDetect).calls, 1u);
}

TEST(HandTrackerTwo, LosingOneHandKeepsTheOther) {
  RecordingTimingSink m;
  const auto f = LoadRawFixture("hand_rgb");
  const auto composite = TwoHandComposite(f);
  const auto left_only = SideBySide(f, BlackLike(f));

  HandTrackerOnnx t(DefaultTestConfig(/*max_hands=*/2), &m);
  std::vector<HandObservation> obs;

  t.Process(composite.view, 0, obs);
  ASSERT_EQ(obs.size(), 2u);
  const std::uint32_t left_id = InHalf(obs, /*left=*/true).track_id;
  const std::uint32_t right_id = InHalf(obs, /*left=*/false).track_id;
  ASSERT_NE(left_id, right_id);
  ASSERT_EQ(m.Get(TimingStage::PalmDetect).calls, 1u);

  t.Process(left_only.view, 1, obs);
  ASSERT_EQ(obs.size(), 1u) << "the right hand's slot should have dropped out";
  EXPECT_TRUE(InLeftHalf(obs[0])) << "the wrong hand survived";
  EXPECT_EQ(obs[0].track_id, left_id);
  EXPECT_NE(obs[0].track_id, right_id);

  EXPECT_EQ(m.Get(TimingStage::PalmDetect).calls, 1u);

  t.Process(left_only.view, 2, obs);
  ASSERT_EQ(obs.size(), 1u);
  EXPECT_TRUE(InLeftHalf(obs[0]));
  EXPECT_EQ(obs[0].track_id, left_id)
      << "the surviving hand's track was dropped and re-acquired; only the "
         "slot whose presence fell below min_presence may be deactivated";
  EXPECT_EQ(m.Get(TimingStage::PalmDetect).calls, 2u);
}

TEST(HandTrackerTwo, DetectorRunsOnlyForTheMissingHand) {
  RecordingTimingSink m;
  const auto f = LoadRawFixture("hand_rgb");
  const auto composite = TwoHandComposite(f);
  const auto left_only = SideBySide(f, BlackLike(f));

  HandTrackerOnnx t(DefaultTestConfig(/*max_hands=*/2), &m);
  std::vector<HandObservation> obs;

  t.Process(composite.view, 0, obs);
  ASSERT_EQ(obs.size(), 2u);
  const std::uint32_t left_id = InHalf(obs, /*left=*/true).track_id;

  t.Process(left_only.view, 1, obs);
  ASSERT_EQ(obs.size(), 1u);
  ASSERT_EQ(obs[0].track_id, left_id);
  const std::uint64_t before = m.Get(TimingStage::PalmDetect).calls;
  ASSERT_EQ(before, 1u);

  t.Process(composite.view, 2, obs);
  EXPECT_EQ(m.Get(TimingStage::PalmDetect).calls, before + 1u)
      << "the detector must run exactly once, over the whole frame";
  ASSERT_EQ(obs.size(), 2u);

  EXPECT_EQ(InHalf(obs, /*left=*/true).track_id, left_id);
  EXPECT_NE(InLeftHalf(obs[0]), InLeftHalf(obs[1]))
      << "the re-detection stacked a second slot onto the tracked hand";
  const std::uint32_t new_right_id = InHalf(obs, /*left=*/false).track_id;
  EXPECT_NE(new_right_id, 0u);
  EXPECT_NE(new_right_id, left_id);
}

TEST(HandTrackerTwo, AssociationFollowsAMovingHand) {
  constexpr int kShiftPerFrame = 120;

  RecordingTimingSink m;
  const auto f = LoadRawFixture("hand_rgb");
  const auto black = BlackLike(f);
  const auto frame0 = SideBySide(f, black);
  const auto frame1 = SideBySide(ShiftX(f, kShiftPerFrame), black);
  const auto frame2 = SideBySide(ShiftX(f, 2 * kShiftPerFrame), black);

  HandTrackerOnnx t(DefaultTestConfig(/*max_hands=*/2), &m);
  std::vector<HandObservation> obs;

  t.Process(frame0.view, 0, obs);
  ASSERT_EQ(obs.size(), 1u);
  const std::uint32_t id = obs[0].track_id;
  const float x0 = MeanX(obs[0]);

  t.Process(frame1.view, 1, obs);
  ASSERT_EQ(obs.size(), 1u) << "landmark tracking lost the hand on frame 1";
  ASSERT_EQ(obs[0].track_id, id);
  const float x1 = MeanX(obs[0]);

  t.Process(frame2.view, 2, obs);

  ASSERT_EQ(obs.size(), 1u)
      << "the moved hand was re-detected as a second, new hand: the "
         "association rect is not being refreshed from each frame's "
         "landmarks, so it still describes where the hand was on frame 0";
  EXPECT_EQ(obs[0].track_id, id)
      << "the moved hand lost its track id";
  const float x2 = MeanX(obs[0]);

  EXPECT_GT(x1, x0 + 0.02f);
  EXPECT_GT(x2, x1 + 0.02f);
  EXPECT_LT(x2, 0.5f);

  EXPECT_EQ(m.Get(TimingStage::PalmDetect).calls, 3u);
}

TEST(HandTrackerTwo, NeverExceedsMaxHands) {
  RecordingTimingSink m;
  const auto f = LoadRawFixture("hand_rgb");
  const auto three = SideBySide(SideBySide(f, MirrorX(f)), f);
  ASSERT_EQ(three.view.width, 3 * kHalfW);
  ASSERT_EQ(three.view.height, kHalfH);

  HandTrackerOnnx t(DefaultTestConfig(/*max_hands=*/2), &m);
  std::vector<HandObservation> obs;
  t.Process(three.view, 0, obs);
  EXPECT_EQ(obs.size(), 2u);

  ASSERT_EQ(obs.size(), 2u);
  EXPECT_NE(obs[0].track_id, obs[1].track_id);

  t.Process(three.view, 1, obs);
  EXPECT_EQ(obs.size(), 2u);
}

TEST(HandTrackerTwo, MaxHandsOneStillWorks) {
  RecordingTimingSink m;
  const auto f = LoadRawFixture("hand_rgb");
  HandTrackerOnnx t(DefaultTestConfig(/*max_hands=*/1), &m);
  std::vector<HandObservation> obs;
  for (int i = 0; i < 5; ++i) {
    t.Process(f.view, i, obs);
    ASSERT_EQ(obs.size(), 1u) << "lost the track on frame " << i;
  }
  EXPECT_EQ(m.Get(TimingStage::PalmDetect).calls, 1u);
  EXPECT_EQ(m.Get(TimingStage::Landmark).calls, 5u);

  RecordingTimingSink m2;
  const auto composite = TwoHandComposite(f);
  HandTrackerOnnx t2(DefaultTestConfig(/*max_hands=*/1), &m2);
  std::vector<HandObservation> obs2;
  t2.Process(composite.view, 0, obs2);
  EXPECT_EQ(obs2.size(), 1u) << "max_hands = 1 must cap a two-hand frame";
  EXPECT_EQ(m2.Get(TimingStage::Landmark).calls, 1u);
}
