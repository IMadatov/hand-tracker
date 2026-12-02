#include "ht/anchors.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

using ht::Anchor;
using ht::AnchorOptions;
using ht::GenerateAnchors;
using ht::PalmAnchorOptions;

namespace {
// Recorded in docs/models.md, observed three independent ways: ONNX output
// tensor shapes [1, 2016, 18] / [1, 2016, 1], the literal num_boxes: 2016
// field in palm_detection_cpu.pbtxt, and the generation arithmetic itself
// (576*2 + 144*3*2 = 2016).
constexpr std::size_t kAnchorCountFromModelsMd = 2016;
}  // namespace

TEST(Anchors, PalmAnchorCountMatchesModelOutputRows) {
  EXPECT_EQ(GenerateAnchors(PalmAnchorOptions()).size(), kAnchorCountFromModelsMd);
}

TEST(Anchors, FirstAnchorIsCenteredInFirstCell) {
  const std::vector<Anchor> anchors = GenerateAnchors(PalmAnchorOptions());
  ASSERT_FALSE(anchors.empty());
  const Anchor& a0 = anchors.front();
  EXPECT_NEAR(a0.x_center, 0.5f / 24.0f, 1e-6f);
  EXPECT_NEAR(a0.y_center, 0.5f / 24.0f, 1e-6f);
  EXPECT_FLOAT_EQ(a0.w, 1.0f);
  EXPECT_FLOAT_EQ(a0.h, 1.0f);
}

TEST(Anchors, AnchorsAreGroupedByStrideInOrder) {
  const std::vector<Anchor> anchors = GenerateAnchors(PalmAnchorOptions());
  ASSERT_EQ(anchors.size(), std::size_t{2016});

  constexpr std::size_t kStride8Count = 576 * 2;  // 1152
  constexpr float kStride8CellSize = 1.0f / 24.0f;
  constexpr float kStride16CellSize = 1.0f / 12.0f;

  for (std::size_t i = 0; i < kStride8Count; ++i) {
    const Anchor& a = anchors[i];
    const float scaled_x = a.x_center / kStride8CellSize - 0.5f;
    const float scaled_y = a.y_center / kStride8CellSize - 0.5f;
    EXPECT_NEAR(scaled_x, std::round(scaled_x), 1e-4f);
    EXPECT_NEAR(scaled_y, std::round(scaled_y), 1e-4f);
  }

  for (std::size_t i = kStride8Count; i < anchors.size(); ++i) {
    const Anchor& a = anchors[i];
    const float scaled_x = a.x_center / kStride16CellSize - 0.5f;
    const float scaled_y = a.y_center / kStride16CellSize - 0.5f;
    EXPECT_NEAR(scaled_x, std::round(scaled_x), 1e-4f);
    EXPECT_NEAR(scaled_y, std::round(scaled_y), 1e-4f);
  }

  EXPECT_NEAR(anchors[1].x_center, anchors[0].x_center, 1e-6f);
  EXPECT_NEAR(anchors[1].y_center, anchors[0].y_center, 1e-6f);
  EXPECT_NEAR(anchors[2].x_center, anchors[0].x_center + kStride8CellSize,
              1e-6f);
  EXPECT_NEAR(anchors[2].y_center, anchors[0].y_center, 1e-6f);

  const Anchor& s16 = anchors[kStride8Count];
  for (std::size_t k = 1; k < 6; ++k) {
    const Anchor& a = anchors[kStride8Count + k];
    EXPECT_NEAR(a.x_center, s16.x_center, 1e-6f)
        << "stride-16 anchor " << k
        << " must share cell 0's center (cell-major emission)";
    EXPECT_NEAR(a.y_center, s16.y_center, 1e-6f)
        << "stride-16 anchor " << k
        << " must share cell 0's center (cell-major emission)";
  }
  const Anchor& s16_next_cell = anchors[kStride8Count + 6];
  EXPECT_NEAR(s16_next_cell.x_center, s16.x_center + kStride16CellSize, 1e-6f)
      << "the 7th stride-16 anchor must advance to the next cell";
  EXPECT_NEAR(s16_next_cell.y_center, s16.y_center, 1e-6f);
}

TEST(Anchors, DuplicateStridesProduceDistinctAnchorsPerLayer) {
  const std::vector<Anchor> anchors = GenerateAnchors(PalmAnchorOptions());
  constexpr std::size_t kStride8Count = 576 * 2;
  constexpr float kStride16CellSize = 1.0f / 12.0f;
  const std::size_t stride16_count = anchors.size() - kStride8Count;
  EXPECT_EQ(stride16_count, std::size_t{144 * 6});
  EXPECT_EQ(stride16_count, std::size_t{864});

  constexpr std::size_t kAnchorsPerStride16Cell = 6;
  ASSERT_EQ(stride16_count % kAnchorsPerStride16Cell, std::size_t{0});
  const std::size_t num_cells = stride16_count / kAnchorsPerStride16Cell;
  EXPECT_EQ(num_cells, std::size_t{144});

  for (std::size_t cell = 0; cell < num_cells; ++cell) {
    const std::size_t base = kStride8Count + cell * kAnchorsPerStride16Cell;
    const Anchor& first = anchors[base];
    for (std::size_t k = 1; k < kAnchorsPerStride16Cell; ++k) {
      EXPECT_NEAR(anchors[base + k].x_center, first.x_center, 1e-6f)
          << "stride-16 cell " << cell << " anchor " << k
          << ": each cell's 6 anchors must be contiguous";
      EXPECT_NEAR(anchors[base + k].y_center, first.y_center, 1e-6f)
          << "stride-16 cell " << cell << " anchor " << k
          << ": each cell's 6 anchors must be contiguous";
    }
    if (cell + 1 < num_cells) {
      const Anchor& next = anchors[base + kAnchorsPerStride16Cell];
      const bool advanced =
          std::abs(next.x_center - first.x_center) > 0.5f * kStride16CellSize ||
          std::abs(next.y_center - first.y_center) > 0.5f * kStride16CellSize;
      EXPECT_TRUE(advanced)
          << "stride-16 chunk " << cell + 1
          << " must be a different cell than chunk " << cell;
    }
  }
}
