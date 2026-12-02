#include "ht/hand_tracker_onnx.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "fixture_image.hpp"
#include "ht/hand_observation.hpp"
#include "ht/hand_tracker.hpp"

using ht::Handedness;
using ht::HandObservation;
using ht::HandTrackerOnnx;
using ht::TimingStage;
using ht_test::DefaultTestConfig;
using ht_test::LoadRawFixture;
using ht_test::RecordingTimingSink;
using ht_test::SolidImage;

namespace {

constexpr int kFixtureW = 640;
constexpr int kFixtureH = 480;
constexpr std::uint8_t kMidGray = 128;

struct PaddedSquare {
  ht_test::OwnedImage image;
  int pad_rows;
};

PaddedSquare MakeBlackPaddedSquare(const ht::ImageView& src) {
  const int side = src.width;
  EXPECT_GE(src.width, src.height)
      << "MakeBlackPaddedSquare needs a landscape source";

  PaddedSquare out;
  out.pad_rows = (src.width - src.height) / 2;
  out.image.pixels.assign(static_cast<std::size_t>(side) * side * 3u, 0);
  for (int y = 0; y < src.height; ++y) {
    const std::uint8_t* s = src.data + static_cast<std::size_t>(y) * src.stride;
    std::uint8_t* d =
        out.image.pixels.data() +
        static_cast<std::size_t>(y + out.pad_rows) * side * 3u;
    std::memcpy(d, s, static_cast<std::size_t>(src.width) * 3u);
  }
  out.image.view.data = out.image.pixels.data();
  out.image.view.width = side;
  out.image.view.height = side;
  out.image.view.stride = side * 3;
  out.image.view.format = src.format;
  return out;
}

}  // namespace

TEST(HandTracker, FindsOneHandInFixture) {
  RecordingTimingSink m;
  const auto img = LoadRawFixture("hand_rgb");
  HandTrackerOnnx t(DefaultTestConfig(/*max_hands=*/1), &m);
  std::vector<HandObservation> obs;
  t.Process(img.view, 0, obs);
  ASSERT_EQ(obs.size(), 1u);
  for (const auto& p : obs[0].landmarks) {
    EXPECT_GE(p.x, 0.0f);
    EXPECT_LE(p.x, 1.0f);
    EXPECT_GE(p.y, 0.0f);
    EXPECT_LE(p.y, 1.0f);
  }
  EXPECT_GT(obs[0].presence, 0.5f);
  EXPECT_NE(obs[0].handedness, Handedness::Unknown);
}

TEST(HandTracker, LandmarksAreNotAllIdentical) {
  RecordingTimingSink m;
  const auto img = LoadRawFixture("hand_rgb");
  HandTrackerOnnx t(DefaultTestConfig(/*max_hands=*/1), &m);
  std::vector<HandObservation> obs;
  t.Process(img.view, 0, obs);
  ASSERT_EQ(obs.size(), 1u);

  float min_x = obs[0].landmarks[0].x, max_x = min_x;
  float min_y = obs[0].landmarks[0].y, max_y = min_y;
  for (const auto& p : obs[0].landmarks) {
    min_x = std::fmin(min_x, p.x);
    max_x = std::fmax(max_x, p.x);
    min_y = std::fmin(min_y, p.y);
    max_y = std::fmax(max_y, p.y);
  }
  EXPECT_GT(max_x - min_x, 0.02f);
  EXPECT_GT(max_y - min_y, 0.02f);
}

TEST(HandTracker, SkipsPalmDetectorWhileTracking) {
  RecordingTimingSink m;
  const auto img = LoadRawFixture("hand_rgb");
  HandTrackerOnnx t(DefaultTestConfig(/*max_hands=*/1), &m);
  std::vector<HandObservation> obs;
  for (int i = 0; i < 5; ++i) {
    t.Process(img.view, i, obs);
    ASSERT_EQ(obs.size(), 1u) << "lost the track on frame " << i;
  }
  EXPECT_EQ(m.Get(TimingStage::PalmDetect).calls, 1u);
  EXPECT_EQ(m.Get(TimingStage::Landmark).calls, 5u);
}

TEST(HandTracker, EmptyFrameYieldsNoObservationsAndNoError) {
  RecordingTimingSink m;
  const auto blank = SolidImage(kFixtureW, kFixtureH, kMidGray);
  HandTrackerOnnx t(DefaultTestConfig(/*max_hands=*/1), &m);
  std::vector<HandObservation> obs;
  ASSERT_NO_THROW(t.Process(blank.view, 0, obs));
  EXPECT_TRUE(obs.empty());
  EXPECT_EQ(m.Get(TimingStage::PalmDetect).calls, 1u);
}

TEST(HandTracker, ReDetectsAfterHandDisappears) {
  RecordingTimingSink m;
  const auto img = LoadRawFixture("hand_rgb");
  const auto blank = SolidImage(kFixtureW, kFixtureH, kMidGray);
  HandTrackerOnnx t(DefaultTestConfig(/*max_hands=*/1), &m);
  std::vector<HandObservation> obs;

  t.Process(img.view, 0, obs);
  ASSERT_EQ(obs.size(), 1u);
  EXPECT_EQ(m.Get(TimingStage::PalmDetect).calls, 1u);
  const std::uint32_t first_id = obs[0].track_id;
  EXPECT_NE(first_id, 0u);

  t.Process(blank.view, 1, obs);
  EXPECT_TRUE(obs.empty());

  t.Process(img.view, 2, obs);
  EXPECT_EQ(m.Get(TimingStage::PalmDetect).calls, 2u);
  ASSERT_EQ(obs.size(), 1u);
  EXPECT_NE(obs[0].track_id, 0u);
  EXPECT_NE(obs[0].track_id, first_id)
      << "re-detection reused the lost track's id";
}

TEST(HandTracker, ResetClearsTrackingState) {
  RecordingTimingSink m;
  const auto img = LoadRawFixture("hand_rgb");
  HandTrackerOnnx t(DefaultTestConfig(/*max_hands=*/1), &m);
  std::vector<HandObservation> obs;

  t.Process(img.view, 0, obs);
  ASSERT_EQ(obs.size(), 1u);
  EXPECT_EQ(m.Get(TimingStage::PalmDetect).calls, 1u);

  t.Reset();

  t.Process(img.view, 1, obs);
  EXPECT_EQ(m.Get(TimingStage::PalmDetect).calls, 2u);
  EXPECT_EQ(obs.size(), 1u);
}

TEST(HandTracker, PopulatesTimestampFromArgument) {
  RecordingTimingSink m;
  const auto img = LoadRawFixture("hand_rgb");
  HandTrackerOnnx t(DefaultTestConfig(/*max_hands=*/1), &m);
  std::vector<HandObservation> obs;

  constexpr std::int64_t kTs1 = 1234567;
  t.Process(img.view, kTs1, obs);
  ASSERT_EQ(obs.size(), 1u);
  EXPECT_EQ(obs[0].timestamp_us, kTs1);

  constexpr std::int64_t kTs2 = 9876543210;
  t.Process(img.view, kTs2, obs);
  ASSERT_EQ(obs.size(), 1u);
  EXPECT_EQ(obs[0].timestamp_us, kTs2);
}

TEST(HandTracker, LetterboxMatchesPaddedSquareInput) {
  RecordingTimingSink m1, m2;
  const auto img = LoadRawFixture("hand_rgb");
  ASSERT_EQ(img.view.width, kFixtureW);
  ASSERT_EQ(img.view.height, kFixtureH);

  const auto padded = MakeBlackPaddedSquare(img.view);
  ASSERT_EQ(padded.image.view.width, kFixtureW);
  ASSERT_EQ(padded.image.view.height, kFixtureW);
  ASSERT_EQ(padded.pad_rows, (kFixtureW - kFixtureH) / 2);

  std::vector<HandObservation> a, b;
  HandTrackerOnnx t1(DefaultTestConfig(/*max_hands=*/1), &m1);
  t1.Process(img.view, 0, a);
  HandTrackerOnnx t2(DefaultTestConfig(/*max_hands=*/1), &m2);
  t2.Process(padded.image.view, 0, b);

  ASSERT_EQ(a.size(), 1u);
  ASSERT_EQ(b.size(), 1u);

  for (int i = 0; i < 21; ++i) {
    const float ax = a[0].landmarks[i].x * kFixtureW;
    const float ay = a[0].landmarks[i].y * kFixtureH;
    const float bx = b[0].landmarks[i].x * kFixtureW;
    const float by = b[0].landmarks[i].y * kFixtureW -
                     static_cast<float>(padded.pad_rows);
    EXPECT_NEAR(ax, bx, 6.0f) << "landmark " << i << " x";
    EXPECT_NEAR(ay, by, 6.0f) << "landmark " << i << " y";
  }
}

TEST(HandTracker, RejectsOutOfRangeMaxHands) {
  RecordingTimingSink m;
  EXPECT_NO_THROW(HandTrackerOnnx(DefaultTestConfig(/*max_hands=*/1), &m));
  EXPECT_NO_THROW(HandTrackerOnnx(DefaultTestConfig(/*max_hands=*/2), &m));
  EXPECT_THROW(HandTrackerOnnx(DefaultTestConfig(/*max_hands=*/0), &m),
               std::invalid_argument);
  EXPECT_THROW(HandTrackerOnnx(DefaultTestConfig(/*max_hands=*/-1), &m),
               std::invalid_argument);
  EXPECT_NO_THROW(HandTrackerOnnx(DefaultTestConfig(/*max_hands=*/32), &m));
  EXPECT_THROW(HandTrackerOnnx(DefaultTestConfig(/*max_hands=*/33), &m),
               std::invalid_argument);
}

TEST(HandTracker, DefaultConfigConstructs) {
  RecordingTimingSink m;
  ht::HandTrackerConfig cfg = DefaultTestConfig(/*max_hands=*/1);
  cfg.max_hands = ht::HandTrackerConfig{}.max_hands;
  ASSERT_EQ(cfg.max_hands, 2);
  EXPECT_NO_THROW(HandTrackerOnnx(cfg, &m));
}
