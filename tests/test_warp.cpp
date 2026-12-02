#include "ht/warp.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

using ht::CropToFrame;
using ht::ImageView;
using ht::PixelFormat;
using ht::Point2;
using ht::RotatedRect;
using ht::WarpOptions;
using ht::WarpToTensorNchw;

namespace {
constexpr float kPi = 3.14159265358979323846f;

// Builds a width x height RGB8 (or BGR8, depending on `format`) buffer with
// the given `stride`, where channel-order-agnostic content pixel (x, y) is
// {x % 256, y % 256, 0} in *RGB* terms. If `format` is Bgr8, the bytes are
// stored as {0, y % 256, x % 256} so that interpreting them as BGR8 still
// yields logical R = x%256, G = y%256, B = 0.
std::vector<std::uint8_t> MakeBuffer(int width, int height, int stride,
                                     PixelFormat format) {
  std::vector<std::uint8_t> buf(static_cast<std::size_t>(stride) * height, 0);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      std::uint8_t* px = &buf[static_cast<std::size_t>(y) * stride + x * 3];
      const std::uint8_t r = static_cast<std::uint8_t>(x % 256);
      const std::uint8_t g = static_cast<std::uint8_t>(y % 256);
      const std::uint8_t b = 0;
      if (format == PixelFormat::Rgb8) {
        px[0] = r;
        px[1] = g;
        px[2] = b;
      } else {
        // Bgr8 storage order: byte0=B, byte1=G, byte2=R.
        px[0] = b;
        px[1] = g;
        px[2] = r;
      }
    }
  }
  return buf;
}

}  // namespace

TEST(Warp, IdentityRoiReproducesSource) {
  constexpr int kSize = 8;
  const std::vector<std::uint8_t> buf =
      MakeBuffer(kSize, kSize, kSize * 3, PixelFormat::Rgb8);
  const ImageView src{buf.data(), kSize, kSize, kSize * 3, PixelFormat::Rgb8};

  const RotatedRect roi{{0.5f, 0.5f}, 1.0f, 1.0f, 0.0f};
  WarpOptions opts;
  opts.side = kSize;
  opts.scale = 1.0f;
  opts.bias = 0.0f;
  opts.output_rgb = true;

  std::vector<float> dst(3 * kSize * kSize, -1.0f);
  WarpToTensorNchw(src, roi, opts, dst.data());

  for (int y = 0; y < kSize; ++y) {
    for (int x = 0; x < kSize; ++x) {
      const float expected_r = static_cast<float>(x % 256);
      const float expected_g = static_cast<float>(y % 256);
      const float expected_b = 0.0f;
      const int idx = y * kSize + x;
      EXPECT_NEAR(dst[0 * kSize * kSize + idx], expected_r, 1e-3f)
          << "x=" << x << " y=" << y;
      EXPECT_NEAR(dst[1 * kSize * kSize + idx], expected_g, 1e-3f)
          << "x=" << x << " y=" << y;
      EXPECT_NEAR(dst[2 * kSize * kSize + idx], expected_b, 1e-3f)
          << "x=" << x << " y=" << y;
    }
  }
}

TEST(Warp, HonorsStridePadding) {
  constexpr int kSize = 8;
  const std::vector<std::uint8_t> packed =
      MakeBuffer(kSize, kSize, 24, PixelFormat::Rgb8);
  const std::vector<std::uint8_t> padded =
      MakeBuffer(kSize, kSize, 40, PixelFormat::Rgb8);

  const ImageView src_packed{packed.data(), kSize, kSize, 24,
                             PixelFormat::Rgb8};
  const ImageView src_padded{padded.data(), kSize, kSize, 40,
                             PixelFormat::Rgb8};

  const RotatedRect roi{{0.5f, 0.5f}, 1.0f, 1.0f, 0.0f};
  WarpOptions opts;
  opts.side = kSize;

  std::vector<float> dst_packed(3 * kSize * kSize, 0.0f);
  std::vector<float> dst_padded(3 * kSize * kSize, 0.0f);
  WarpToTensorNchw(src_packed, roi, opts, dst_packed.data());
  WarpToTensorNchw(src_padded, roi, opts, dst_padded.data());

  ASSERT_EQ(dst_packed.size(), dst_padded.size());
  for (std::size_t i = 0; i < dst_packed.size(); ++i) {
    EXPECT_EQ(dst_packed[i], dst_padded[i]) << "mismatch at index " << i;
  }
}

TEST(Warp, SamplingOutsideSourceIsZero) {
  constexpr int kSize = 8;
  const std::vector<std::uint8_t> buf =
      MakeBuffer(kSize, kSize, kSize * 3, PixelFormat::Rgb8);
  const ImageView src{buf.data(), kSize, kSize, kSize * 3, PixelFormat::Rgb8};

  // Centered at 0.95, 0.95 with w=h=0.4: extends well past the right/bottom
  // edges of the 8x8 source.
  const RotatedRect roi{{0.95f, 0.95f}, 0.4f, 0.4f, 0.0f};
  WarpOptions opts;
  opts.side = 8;
  opts.scale = 1.0f;

  std::vector<float> dst(3 * opts.side * opts.side, -1.0f);
  WarpToTensorNchw(src, roi, opts, dst.data());

  const int side = opts.side;
  for (int c = 0; c < 3; ++c) {
    const int idx = (side - 1) * side + (side - 1);
    EXPECT_EQ(dst[c * side * side + idx], 0.0f);
  }
}

TEST(Warp, QuarterTurnRotationMapsCornersCorrectly) {
  constexpr int kSize = 8;
  std::vector<std::uint8_t> buf(static_cast<std::size_t>(kSize) * kSize * 3,
                                0);
  // Bright pixel at the top-left corner (0,0).
  buf[0] = 255;
  buf[1] = 255;
  buf[2] = 255;
  const ImageView src{buf.data(), kSize, kSize, kSize * 3, PixelFormat::Rgb8};

  const RotatedRect roi{{0.5f, 0.5f}, 1.0f, 1.0f, kPi / 2.0f};
  WarpOptions opts;
  opts.side = kSize;
  opts.scale = 1.0f;

  std::vector<float> dst(3 * kSize * kSize, -1.0f);
  WarpToTensorNchw(src, roi, opts, dst.data());

  // Find the brightest output pixel in the red channel plane.
  int best_idx = 0;
  float best_val = -1.0f;
  for (int i = 0; i < kSize * kSize; ++i) {
    if (dst[i] > best_val) {
      best_val = dst[i];
      best_idx = i;
    }
  }
  const int best_x = best_idx % kSize;
  const int best_y = best_idx / kSize;

  EXPECT_LE(best_x, 1);
  EXPECT_GE(best_y, kSize - 2);
}

TEST(Warp, OutputRgbFalseSwapsChannelOrder) {
  constexpr int kSize = 8;
  const std::vector<std::uint8_t> buf =
      MakeBuffer(kSize, kSize, kSize * 3, PixelFormat::Bgr8);
  const ImageView src{buf.data(), kSize, kSize, kSize * 3, PixelFormat::Bgr8};

  const RotatedRect roi{{0.5f, 0.5f}, 1.0f, 1.0f, 0.0f};
  WarpOptions opts_rgb;
  opts_rgb.side = kSize;
  opts_rgb.scale = 1.0f;
  opts_rgb.output_rgb = true;

  WarpOptions opts_bgr = opts_rgb;
  opts_bgr.output_rgb = false;

  std::vector<float> dst_rgb(3 * kSize * kSize, 0.0f);
  std::vector<float> dst_bgr(3 * kSize * kSize, 0.0f);
  WarpToTensorNchw(src, roi, opts_rgb, dst_rgb.data());
  WarpToTensorNchw(src, roi, opts_bgr, dst_bgr.data());

  const int plane = kSize * kSize;

  const int probe = 3 * kSize + 5;  // (x=5, y=3)
  EXPECT_FLOAT_EQ(dst_rgb[0 * plane + probe], 5.0f);
  EXPECT_FLOAT_EQ(dst_rgb[1 * plane + probe], 3.0f);
  EXPECT_FLOAT_EQ(dst_rgb[2 * plane + probe], 0.0f);

  // Plane 1 (green) is identical regardless of output order.
  for (int i = 0; i < plane; ++i) {
    EXPECT_FLOAT_EQ(dst_rgb[plane + i], dst_bgr[plane + i]);
  }
  // Planes 0 and 2 are swapped between the two outputs.
  bool differs0 = false;
  bool differs2 = false;
  for (int i = 0; i < plane; ++i) {
    if (dst_rgb[0 * plane + i] != dst_bgr[0 * plane + i]) differs0 = true;
    if (dst_rgb[2 * plane + i] != dst_bgr[2 * plane + i]) differs2 = true;
    EXPECT_FLOAT_EQ(dst_rgb[0 * plane + i], dst_bgr[2 * plane + i]);
    EXPECT_FLOAT_EQ(dst_rgb[2 * plane + i], dst_bgr[0 * plane + i]);
  }
  EXPECT_TRUE(differs0);
  EXPECT_TRUE(differs2);
}

TEST(Warp, CropToFrameRoundTripsWarpCenter) {
  // A rotated, non-square roi: the crop center must always map back to the
  // roi's own center, regardless of rotation or aspect.
  const RotatedRect roi{{0.3f, 0.7f}, 0.4f, 0.2f, 0.37f};
  const float aspect = 1.77f;
  const Point2 p = CropToFrame(roi, aspect, {0.5f, 0.5f});
  EXPECT_NEAR(p.x, roi.center.x, 1e-6f);
  EXPECT_NEAR(p.y, roi.center.y, 1e-6f);
}

TEST(Warp, CropToFrameMapsOffCentrePointThroughRotationAndAspect) {
  const RotatedRect roi{{0.5f, 0.5f}, 0.5f, 0.25f, kPi / 2.0f};
  const float aspect = 2.0f;
  const Point2 p = CropToFrame(roi, aspect, {1.0f, 0.5f});
  EXPECT_NEAR(p.x, 0.5f, 1e-5f);
  EXPECT_NEAR(p.y, 1.0f, 1e-5f);
}

TEST(Warp, ChannelOrderForAllFormatAndOutputCombinations) {
  constexpr int kSize = 4;
  constexpr std::uint8_t kR = 200;
  constexpr std::uint8_t kG = 120;
  constexpr std::uint8_t kB = 60;

  struct Combo {
    PixelFormat format;
    bool output_rgb;
  };
  const Combo combos[] = {
      {PixelFormat::Rgb8, true},
      {PixelFormat::Rgb8, false},
      {PixelFormat::Bgr8, true},
      {PixelFormat::Bgr8, false},
  };

  for (const Combo& c : combos) {
    // Store the uniform logical colour in the source's own byte order.
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(kSize) * kSize * 3,
                                  0);
    for (int i = 0; i < kSize * kSize; ++i) {
      std::uint8_t* px = &buf[static_cast<std::size_t>(i) * 3];
      if (c.format == PixelFormat::Rgb8) {
        px[0] = kR;
        px[1] = kG;
        px[2] = kB;
      } else {
        px[0] = kB;
        px[1] = kG;
        px[2] = kR;
      }
    }
    const ImageView src{buf.data(), kSize, kSize, kSize * 3, c.format};

    const RotatedRect roi{{0.5f, 0.5f}, 1.0f, 1.0f, 0.0f};
    WarpOptions opts;
    opts.side = kSize;
    opts.scale = 1.0f;
    opts.bias = 0.0f;
    opts.output_rgb = c.output_rgb;

    std::vector<float> dst(3 * kSize * kSize, -1.0f);
    WarpToTensorNchw(src, roi, opts, dst.data());

    const float expect_plane0 = c.output_rgb ? static_cast<float>(kR)
                                             : static_cast<float>(kB);
    const float expect_plane1 = static_cast<float>(kG);
    const float expect_plane2 = c.output_rgb ? static_cast<float>(kB)
                                             : static_cast<float>(kR);

    const int plane = kSize * kSize;
    const char* fmt_name =
        (c.format == PixelFormat::Rgb8) ? "Rgb8" : "Bgr8";
    SCOPED_TRACE(testing::Message() << "format=" << fmt_name
                                    << " output_rgb=" << c.output_rgb);

    for (int i = 0; i < plane; ++i) {
      EXPECT_FLOAT_EQ(dst[0 * plane + i], expect_plane0) << "idx " << i;
      EXPECT_FLOAT_EQ(dst[1 * plane + i], expect_plane1) << "idx " << i;
      EXPECT_FLOAT_EQ(dst[2 * plane + i], expect_plane2) << "idx " << i;
    }
  }
}

TEST(Warp, AppliesScaleAndBias) {
  constexpr int kSize = 8;
  const std::vector<std::uint8_t> buf =
      MakeBuffer(kSize, kSize, kSize * 3, PixelFormat::Rgb8);
  const ImageView src{buf.data(), kSize, kSize, kSize * 3, PixelFormat::Rgb8};

  const RotatedRect roi{{0.5f, 0.5f}, 1.0f, 1.0f, 0.0f};
  WarpOptions opts;
  opts.side = kSize;
  opts.scale = 2.0f / 255.0f;  // non-default
  opts.bias = -1.0f;           // non-zero
  opts.output_rgb = true;

  std::vector<float> dst(3 * kSize * kSize, 0.0f);
  WarpToTensorNchw(src, roi, opts, dst.data());

  // Logical pixel (x=6, y=4) is R = 6, G = 4, B = 0.
  const int plane = kSize * kSize;
  const int probe = 4 * kSize + 6;
  EXPECT_FLOAT_EQ(dst[0 * plane + probe], 6.0f * opts.scale + opts.bias);
  EXPECT_FLOAT_EQ(dst[1 * plane + probe], 4.0f * opts.scale + opts.bias);
  EXPECT_FLOAT_EQ(dst[2 * plane + probe], 0.0f * opts.scale + opts.bias);

  // The bias must actually be present: a zero-valued channel maps to the
  // bias itself, not to zero.
  EXPECT_FLOAT_EQ(dst[2 * plane + probe], -1.0f);
}

TEST(Warp, NhwcIsAPermutationOfNchw) {
  constexpr int kW = 11;
  constexpr int kH = 7;
  constexpr int kStride = kW * 3 + 5;  // padded rows
  constexpr int kSide = 9;
  const std::vector<std::uint8_t> buf =
      MakeBuffer(kW, kH, kStride, PixelFormat::Bgr8);
  const ImageView src{buf.data(), kW, kH, kStride, PixelFormat::Bgr8};

  const RotatedRect roi{{0.6f, 0.45f}, 1.4f, 0.8f, 0.37f * kPi};
  WarpOptions opts;
  opts.side = kSide;
  opts.scale = 1.0f / 255.0f;
  opts.bias = 0.125f;
  opts.output_rgb = true;

  std::vector<float> nchw(3 * kSide * kSide, 0.0f);
  std::vector<float> nhwc(3 * kSide * kSide, 0.0f);
  ht::WarpToTensorNchw(src, roi, opts, nchw.data());
  ht::WarpToTensorNhwc(src, roi, opts, nhwc.data());

  const int plane = kSide * kSide;
  for (int y = 0; y < kSide; ++y) {
    for (int x = 0; x < kSide; ++x) {
      const int idx = y * kSide + x;
      for (int c = 0; c < 3; ++c) {
        EXPECT_FLOAT_EQ(nhwc[idx * 3 + c], nchw[c * plane + idx])
            << "x=" << x << " y=" << y << " c=" << c;
      }
    }
  }

  // Guards the degenerate "both are all-bias" pass: the sampled content must
  // actually vary, or the permutation check above is vacuous.
  const float first = nhwc[0];
  bool varies = false;
  for (float v : nhwc) {
    if (v != first) {
      varies = true;
      break;
    }
  }
  EXPECT_TRUE(varies);
}
