#include "ht/palm_decode.hpp"

#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include "ht/anchors.hpp"
#include "ht/geometry.hpp"

using ht::Anchor;
using ht::DecodePalmDetections;
using ht::PalmDecodeDefaults;
using ht::PalmDecodeOptions;
using ht::PalmDetection;

namespace {

// Builds a flat raw_boxes array of anchors.size() * 18 floats, all zero,
// ready for individual rows to be overwritten by each test.
std::vector<float> ZeroBoxes(std::size_t n) {
  return std::vector<float>(n * 18, 0.0f);
}

// Builds a flat raw_scores array of anchors.size() floats, all at a
// strongly-below-threshold logit (-4 => sigmoid ~0.018), ready for
// individual entries to be overwritten.
std::vector<float> LowScores(std::size_t n) {
  return std::vector<float>(n, -4.0f);
}

PalmDecodeOptions DefaultsForSyntheticAnchors() {
  // models.md pins x/y/w/h scale at 192.0 regardless of anchor count, so the
  // scale factors are identical for a small synthetic anchor set.
  return PalmDecodeDefaults();
}

}  // namespace

TEST(PalmDecode, SinglePeakDecodesToExpectedBox) {
  std::vector<Anchor> anchors = {Anchor{0.5f, 0.5f, 1.0f, 1.0f}};
  std::vector<float> boxes = ZeroBoxes(anchors.size());
  boxes[0] = 10.0f;
  boxes[1] = 20.0f;
  boxes[2] = 30.0f;
  boxes[3] = 40.0f;
  std::vector<float> scores = {4.0f};

  PalmDecodeOptions o = DefaultsForSyntheticAnchors();
  std::vector<PalmDetection> dets =
      DecodePalmDetections(boxes.data(), scores.data(), anchors, o);

  ASSERT_EQ(dets.size(), 1u);
  EXPECT_NEAR(dets[0].box.x, 0.473958333f, 1e-5f);
  EXPECT_NEAR(dets[0].box.y, 0.5f, 1e-5f);
  EXPECT_NEAR(dets[0].box.w, 0.15625f, 1e-5f);
  EXPECT_NEAR(dets[0].box.h, 0.208333333f, 1e-5f);
  EXPECT_NEAR(dets[0].score, 0.982013790f, 1e-5f);
}

TEST(PalmDecode, ReverseOutputOrderFalseTransposesBoxAndKeypoints) {
  std::vector<Anchor> anchors = {Anchor{0.5f, 0.5f, 1.0f, 1.0f}};
  std::vector<float> boxes = ZeroBoxes(anchors.size());
  boxes[0] = 10.0f;
  boxes[1] = 20.0f;
  boxes[2] = 30.0f;
  boxes[3] = 40.0f;
  boxes[4] = 5.0f;
  boxes[5] = 1.0f;
  std::vector<float> scores = {4.0f};

  PalmDecodeOptions o = DefaultsForSyntheticAnchors();
  o.reverse_output_order = false;
  std::vector<PalmDetection> dets =
      DecodePalmDetections(boxes.data(), scores.data(), anchors, o);

  ASSERT_EQ(dets.size(), 1u);
  EXPECT_NEAR(dets[0].box.x, 0.5f, 1e-5f);
  EXPECT_NEAR(dets[0].box.y, 0.473958333f, 1e-5f);
  EXPECT_NEAR(dets[0].box.w, 0.208333333f, 1e-5f);
  EXPECT_NEAR(dets[0].box.h, 0.15625f, 1e-5f);
  EXPECT_NEAR(dets[0].keypoints[0].x, 0.5f + 1.0f / 192.0f, 1e-5f);
  EXPECT_NEAR(dets[0].keypoints[0].y, 0.5f + 5.0f / 192.0f, 1e-5f);
}

TEST(PalmDecode, BelowThresholdYieldsNothing) {
  std::vector<Anchor> anchors = {Anchor{0.3f, 0.3f, 1.0f, 1.0f},
                                 Anchor{0.7f, 0.7f, 1.0f, 1.0f}};
  std::vector<float> boxes = ZeroBoxes(anchors.size());
  std::vector<float> scores = LowScores(anchors.size());

  PalmDecodeOptions o = DefaultsForSyntheticAnchors();
  std::vector<PalmDetection> dets =
      DecodePalmDetections(boxes.data(), scores.data(), anchors, o);

  EXPECT_TRUE(dets.empty());
}

TEST(PalmDecode, OverlappingDetectionsCollapseToOne) {
  std::vector<Anchor> anchors = {Anchor{0.5f, 0.5f, 1.0f, 1.0f},
                                 Anchor{0.51f, 0.5f, 1.0f, 1.0f}};
  std::vector<float> boxes = ZeroBoxes(anchors.size());
  boxes[0 * 18 + 2] = 40.0f;  // anchor A dw
  boxes[0 * 18 + 3] = 40.0f;  // anchor A dh
  boxes[1 * 18 + 2] = 40.0f;  // anchor B dw
  boxes[1 * 18 + 3] = 40.0f;  // anchor B dh
  for (int k = 0; k < 7; ++k) {
    const float mag_x = 6.0f * static_cast<float>(k + 1);
    const float mag_y = 3.0f * static_cast<float>(k + 1);
    boxes[0 * 18 + 4 + k * 2] = mag_x;       // anchor A keypoint k dx
    boxes[0 * 18 + 4 + k * 2 + 1] = mag_y;   // anchor A keypoint k dy
    boxes[1 * 18 + 4 + k * 2] = -mag_x;      // anchor B keypoint k dx
    boxes[1 * 18 + 4 + k * 2 + 1] = -mag_y;  // anchor B keypoint k dy
  }
  std::vector<float> scores = {3.0f, 1.0f};

  PalmDecodeOptions o = DefaultsForSyntheticAnchors();
  std::vector<PalmDetection> dets =
      DecodePalmDetections(boxes.data(), scores.data(), anchors, o);

  ASSERT_EQ(dets.size(), 1u);
  EXPECT_NEAR(dets[0].score, 0.952574127f, 1e-5f);
  EXPECT_NEAR(dets[0].box.x, 0.400175483f, 1e-5f);
  EXPECT_NEAR(dets[0].box.y, 0.395833333f, 1e-5f);
  EXPECT_NEAR(dets[0].box.w, 0.208333333f, 1e-5f);
  EXPECT_NEAR(dets[0].box.h, 0.208333333f, 1e-5f);
  EXPECT_FALSE(std::abs(dets[0].box.x - 0.395833333f) < 1e-6f)
      << "box must be the weighted average, not candidate A's own box";

  const float kScoreA = 0.952574127f;
  const float kScoreB = 0.731058579f;
  for (int k = 0; k < 7; ++k) {
    const float mag_x = 6.0f * static_cast<float>(k + 1);
    const float mag_y = 3.0f * static_cast<float>(k + 1);
    const float a_x = 0.5f + mag_x / 192.0f;
    const float a_y = 0.5f + mag_y / 192.0f;
    const float b_x = 0.51f - mag_x / 192.0f;
    const float b_y = 0.5f - mag_y / 192.0f;
    const float avg_x = (kScoreA * a_x + kScoreB * b_x) / (kScoreA + kScoreB);
    const float avg_y = (kScoreA * a_y + kScoreB * b_y) / (kScoreA + kScoreB);

    ASSERT_GT(std::abs(a_x - b_x), 1e-3f) << "keypoint " << k;
    ASSERT_GT(std::abs(a_x - avg_x), 1e-3f) << "keypoint " << k;
    ASSERT_GT(std::abs(b_x - avg_x), 1e-3f) << "keypoint " << k;
    ASSERT_GT(std::abs(a_y - b_y), 1e-3f) << "keypoint " << k;
    ASSERT_GT(std::abs(a_y - avg_y), 1e-3f) << "keypoint " << k;
    ASSERT_GT(std::abs(b_y - avg_y), 1e-3f) << "keypoint " << k;

    EXPECT_NEAR(dets[0].keypoints[static_cast<std::size_t>(k)].x, a_x, 1e-5f)
        << "keypoint " << k
        << " x must stay the top candidate's, unaveraged (B's would be "
        << b_x << ", the weighted mean would be " << avg_x << ")";
    EXPECT_NEAR(dets[0].keypoints[static_cast<std::size_t>(k)].y, a_y, 1e-5f)
        << "keypoint " << k
        << " y must stay the top candidate's, unaveraged (B's would be "
        << b_y << ", the weighted mean would be " << avg_y << ")";
  }
}

TEST(PalmDecode, DisjointDetectionsBothSurvive) {
  std::vector<Anchor> anchors = {Anchor{0.2f, 0.2f, 1.0f, 1.0f},
                                 Anchor{0.8f, 0.8f, 1.0f, 1.0f}};
  std::vector<float> boxes = ZeroBoxes(anchors.size());
  boxes[0 * 18 + 2] = 20.0f;
  boxes[0 * 18 + 3] = 20.0f;
  boxes[1 * 18 + 2] = 20.0f;
  boxes[1 * 18 + 3] = 20.0f;
  std::vector<float> scores = {2.0f, 3.5f};

  PalmDecodeOptions o = DefaultsForSyntheticAnchors();
  std::vector<PalmDetection> dets =
      DecodePalmDetections(boxes.data(), scores.data(), anchors, o);

  ASSERT_EQ(dets.size(), 2u);
  EXPECT_NEAR(dets[0].score, 0.970687769f, 1e-5f);
  EXPECT_NEAR(dets[0].box.x, 0.747916667f, 1e-5f);
  EXPECT_NEAR(dets[1].score, 0.880797078f, 1e-5f);
  EXPECT_NEAR(dets[1].box.x, 0.147916667f, 1e-5f);
}

TEST(PalmDecode, ScoreClippingPreventsSigmoidOverflow) {
  std::vector<Anchor> anchors = {Anchor{0.5f, 0.5f, 1.0f, 1.0f}};
  std::vector<float> boxes = ZeroBoxes(anchors.size());
  std::vector<float> scores = {1e9f};

  PalmDecodeOptions o = DefaultsForSyntheticAnchors();
  std::vector<PalmDetection> dets =
      DecodePalmDetections(boxes.data(), scores.data(), anchors, o);

  ASSERT_EQ(dets.size(), 1u);
  EXPECT_FALSE(std::isnan(dets[0].score));
  EXPECT_NEAR(dets[0].score, 1.0f, 1e-6f);
}

TEST(PalmDecode, SevenKeypointsAreDecodedRelativeToAnchor) {
  std::vector<Anchor> anchors = {Anchor{0.5f, 0.5f, 1.0f, 1.0f}};
  std::vector<float> boxes = ZeroBoxes(anchors.size());
  const float kp_offsets[7][2] = {{5, 1},  {2, 8},  {9, 3},  {4, 12},
                                  {15, 6}, {7, 18}, {11, 2}};
  for (int k = 0; k < 7; ++k) {
    boxes[4 + k * 2] = kp_offsets[k][0];
    boxes[4 + k * 2 + 1] = kp_offsets[k][1];
  }
  std::vector<float> scores = {4.0f};

  PalmDecodeOptions o = DefaultsForSyntheticAnchors();
  std::vector<PalmDetection> dets =
      DecodePalmDetections(boxes.data(), scores.data(), anchors, o);

  ASSERT_EQ(dets.size(), 1u);
  for (int k = 0; k < 7; ++k) {
    const float expected_x = 0.5f + kp_offsets[k][0] / 192.0f;
    const float expected_y = 0.5f + kp_offsets[k][1] / 192.0f;
    EXPECT_NEAR(dets[0].keypoints[k].x, expected_x, 1e-5f)
        << "keypoint " << k;
    EXPECT_NEAR(dets[0].keypoints[k].y, expected_y, 1e-5f)
        << "keypoint " << k;
  }
}

TEST(PalmDecode, RespectsMaxResults) {
  std::vector<Anchor> anchors = {Anchor{0.1f, 0.1f, 1.0f, 1.0f},
                                 Anchor{0.5f, 0.5f, 1.0f, 1.0f},
                                 Anchor{0.9f, 0.9f, 1.0f, 1.0f}};
  std::vector<float> boxes = ZeroBoxes(anchors.size());
  for (int i = 0; i < 3; ++i) {
    boxes[i * 18 + 2] = 10.0f;
    boxes[i * 18 + 3] = 10.0f;
  }
  std::vector<float> scores = {1.0f, 3.0f, 2.0f};

  PalmDecodeOptions o = DefaultsForSyntheticAnchors();
  o.max_results = 2;
  std::vector<PalmDetection> dets =
      DecodePalmDetections(boxes.data(), scores.data(), anchors, o);

  ASSERT_EQ(dets.size(), 2u);
  EXPECT_GT(dets[0].score, dets[1].score);
  EXPECT_NEAR(dets[0].score, 1.0f / (1.0f + std::exp(-3.0f)), 1e-5f);
  EXPECT_NEAR(dets[1].score, 1.0f / (1.0f + std::exp(-2.0f)), 1e-5f);
}

TEST(PalmDecode, NonPositiveMaxResultsMeansUnlimited) {
  std::vector<Anchor> anchors;
  const float xs[4] = {0.1f, 0.3f, 0.5f, 0.7f};
  const float ys[3] = {0.15f, 0.5f, 0.85f};
  for (int yi = 0; yi < 3; ++yi) {
    for (int xi = 0; xi < 4; ++xi) {
      anchors.push_back(Anchor{xs[xi], ys[yi], 1.0f, 1.0f});
    }
  }
  ASSERT_EQ(anchors.size(), 12u);

  std::vector<float> boxes = ZeroBoxes(anchors.size());
  std::vector<float> scores(anchors.size());
  for (std::size_t i = 0; i < anchors.size(); ++i) {
    boxes[i * 18 + 2] = 10.0f;
    boxes[i * 18 + 3] = 10.0f;
    scores[i] = 1.0f + 0.1f * static_cast<float>(i);
  }

  PalmDecodeOptions o_neg = DefaultsForSyntheticAnchors();
  o_neg.max_results = -1;
  std::vector<PalmDetection> dets_neg =
      DecodePalmDetections(boxes.data(), scores.data(), anchors, o_neg);
  EXPECT_EQ(dets_neg.size(), anchors.size())
      << "max_results == -1 must mean unlimited, not truncated";

  PalmDecodeOptions o_zero = DefaultsForSyntheticAnchors();
  o_zero.max_results = 0;
  std::vector<PalmDetection> dets_zero =
      DecodePalmDetections(boxes.data(), scores.data(), anchors, o_zero);
  EXPECT_EQ(dets_zero.size(), anchors.size())
      << "max_results == 0 must mean unlimited, not zero results";

  std::vector<PalmDetection> dets_default = DecodePalmDetections(
      boxes.data(), scores.data(), anchors, DefaultsForSyntheticAnchors());
  EXPECT_EQ(dets_default.size(), anchors.size())
      << "PalmDecodeDefaults() must not truncate";

  for (std::size_t i = 1; i < dets_neg.size(); ++i) {
    EXPECT_GE(dets_neg[i - 1].score, dets_neg[i].score)
        << "detection " << i << " breaks descending score order";
  }
  EXPECT_NEAR(dets_neg.front().score, 1.0f / (1.0f + std::exp(-2.1f)), 1e-5f);
}

TEST(PalmDecode, DefaultsMatchModelsMd) {
  PalmDecodeOptions o = PalmDecodeDefaults();
  EXPECT_FLOAT_EQ(o.x_scale, 192.0f);
  EXPECT_FLOAT_EQ(o.y_scale, 192.0f);
  EXPECT_FLOAT_EQ(o.w_scale, 192.0f);
  EXPECT_FLOAT_EQ(o.h_scale, 192.0f);
  EXPECT_FLOAT_EQ(o.min_score, 0.5f);
  EXPECT_FLOAT_EQ(o.score_clipping_thresh, 100.0f);
  EXPECT_FLOAT_EQ(o.nms_iou, 0.3f);
  EXPECT_TRUE(o.reverse_output_order);
  EXPECT_LE(o.max_results, 0);
}
