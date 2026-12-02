#pragma once

// Test-only image fixture and timing sink helpers, shared by single-hand and
// two-hand tracker tests.
//
// Deliberately header-only and dependency-free (fread + <fstream> for the
// sidecar only): the core may not link an image library, and neither may its
// tests. The committed fixture is a raw interleaved RGB8 dump plus a
// "<w> <h> <c>" sidecar.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ht/hand_tracker.hpp"
#include "ht/image_view.hpp"

namespace ht_test {

// Records call counts and cumulative durations per ht::TimingStage.
class RecordingTimingSink : public ht::ITimingSink {
 public:
  struct StageStats {
    std::uint64_t calls = 0;
    double total_ms = 0.0;
  };

  void Record(ht::TimingStage stage, double ms) override {
    StageStats& s = stats_[static_cast<std::size_t>(stage)];
    ++s.calls;
    s.total_ms += ms;
  }

  const StageStats& Get(ht::TimingStage stage) const {
    return stats_[static_cast<std::size_t>(stage)];
  }

 private:
  std::array<StageStats, 5> stats_{};
};

// Pixel storage plus a view onto it. The view's `data` points into `pixels`,
// so OwnedImage must not be copied-then-destroyed while the view is in use;
// hold it by value in the test and use `.view`.
struct OwnedImage {
  std::vector<std::uint8_t> pixels;
  ht::ImageView view;
};

// Reads `<HT_FIXTURE_DIR>/<path_stem>.raw` + `.txt`. The sidecar carries
// "<width> <height> <channels>"; channels must be 3.
inline OwnedImage LoadRawFixture(const char* path_stem) {
  const std::string base = std::string(HT_FIXTURE_DIR) + "/" + path_stem;
  const std::string txt_path = base + ".txt";
  const std::string raw_path = base + ".raw";

  std::ifstream txt(txt_path);
  if (!txt) throw std::runtime_error("cannot open " + txt_path);
  int width = 0, height = 0, channels = 0;
  if (!(txt >> width >> height >> channels)) {
    throw std::runtime_error("malformed sidecar (expected '<w> <h> <c>'): " +
                             txt_path);
  }
  if (width <= 0 || height <= 0) {
    throw std::runtime_error("non-positive dimensions in " + txt_path);
  }
  if (channels != 3) {
    throw std::runtime_error("fixture must have 3 channels, got " +
                             std::to_string(channels) + " in " + txt_path);
  }

  OwnedImage img;
  const std::size_t expected =
      static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3u;
  img.pixels.resize(expected);

  std::FILE* f = std::fopen(raw_path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + raw_path);
  const std::size_t got = std::fread(img.pixels.data(), 1, expected, f);
  std::fclose(f);
  if (got != expected) {
    throw std::runtime_error("short read on " + raw_path + ": expected " +
                             std::to_string(expected) + " bytes, got " +
                             std::to_string(got));
  }

  img.view.data = img.pixels.data();
  img.view.width = width;
  img.view.height = height;
  img.view.stride = width * 3;
  img.view.format = ht::PixelFormat::Rgb8;
  return img;
}

// A uniform `gray` image of the given size. Used for the "no hand in frame"
// cases: models.md records sigmoid(best palm score) = 0.057 on uniform
// mid-grey, well under the 0.5 gate.
inline OwnedImage SolidImage(int w, int h, std::uint8_t gray,
                             ht::PixelFormat format = ht::PixelFormat::Rgb8) {
  OwnedImage img;
  img.pixels.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3u,
                    gray);
  img.view.data = img.pixels.data();
  img.view.width = w;
  img.view.height = h;
  img.view.stride = w * 3;
  img.view.format = format;
  return img;
}

// Returns a horizontally mirrored copy of `src` (column x becomes column
// width-1-x).
inline OwnedImage MirrorX(const OwnedImage& src) {
  OwnedImage out;
  const int w = src.view.width;
  const int h = src.view.height;
  out.pixels.resize(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) *
                    3u);
  for (int y = 0; y < h; ++y) {
    const std::uint8_t* s =
        src.view.data + static_cast<std::size_t>(y) * src.view.stride;
    std::uint8_t* d =
        out.pixels.data() + static_cast<std::size_t>(y) * w * 3u;
    for (int x = 0; x < w; ++x) {
      const std::uint8_t* sp = s + static_cast<std::size_t>(w - 1 - x) * 3u;
      std::uint8_t* dp = d + static_cast<std::size_t>(x) * 3u;
      dp[0] = sp[0];
      dp[1] = sp[1];
      dp[2] = sp[2];
    }
  }
  out.view.data = out.pixels.data();
  out.view.width = w;
  out.view.height = h;
  out.view.stride = w * 3;
  out.view.format = src.view.format;
  return out;
}

// Composites `a` and `b` into one image of width a.w + b.w, with `a` on the
// left. Both inputs must have the same height and the same pixel format.
inline OwnedImage SideBySide(const OwnedImage& a, const OwnedImage& b) {
  if (a.view.height != b.view.height) {
    throw std::runtime_error("SideBySide: inputs must have equal height");
  }
  if (a.view.format != b.view.format) {
    throw std::runtime_error("SideBySide: inputs must have the same format");
  }
  const int h = a.view.height;
  const int w = a.view.width + b.view.width;

  OwnedImage out;
  out.pixels.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) *
                        3u,
                    0);
  const int stride = w * 3;
  for (int y = 0; y < h; ++y) {
    std::uint8_t* d =
        out.pixels.data() + static_cast<std::size_t>(y) * stride;
    std::memcpy(d, a.view.data + static_cast<std::size_t>(y) * a.view.stride,
                static_cast<std::size_t>(a.view.width) * 3u);
    std::memcpy(d + static_cast<std::size_t>(a.view.width) * 3u,
                b.view.data + static_cast<std::size_t>(y) * b.view.stride,
                static_cast<std::size_t>(b.view.width) * 3u);
  }
  out.view.data = out.pixels.data();
  out.view.width = w;
  out.view.height = h;
  out.view.stride = stride;
  out.view.format = a.view.format;
  return out;
}

// A black image the same size and format as `like`.
inline OwnedImage BlackLike(const OwnedImage& like) {
  return SolidImage(like.view.width, like.view.height, 0, like.view.format);
}

// Translates `src` horizontally by `dx` pixels (positive = to the right),
// into an image of the SAME size and format; vacated columns are filled with
// black and content shifted past an edge is dropped.
inline OwnedImage ShiftX(const OwnedImage& src, int dx) {
  const int w = src.view.width;
  const int h = src.view.height;
  OwnedImage out;
  out.pixels.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) *
                        3u,
                    0);
  for (int y = 0; y < h; ++y) {
    const std::uint8_t* s =
        src.view.data + static_cast<std::size_t>(y) * src.view.stride;
    std::uint8_t* d =
        out.pixels.data() + static_cast<std::size_t>(y) * w * 3u;
    for (int x = 0; x < w; ++x) {
      const int sx = x - dx;
      if (sx < 0 || sx >= w) continue;
      const std::uint8_t* sp = s + static_cast<std::size_t>(sx) * 3u;
      std::uint8_t* dp = d + static_cast<std::size_t>(x) * 3u;
      dp[0] = sp[0];
      dp[1] = sp[1];
      dp[2] = sp[2];
    }
  }
  out.view.data = out.pixels.data();
  out.view.width = w;
  out.view.height = h;
  out.view.stride = w * 3;
  out.view.format = src.view.format;
  return out;
}

// Model paths come from compile definitions CMake fills in from
// HT_PALM_MODEL / HT_LANDMARK_MODEL, so tests never hardcode a build path.
inline ht::HandTrackerConfig DefaultTestConfig(int max_hands) {
  ht::HandTrackerConfig cfg;
  cfg.palm_model_path = HT_PALM_MODEL_PATH;
  cfg.landmark_model_path = HT_LANDMARK_MODEL_PATH;
  cfg.max_hands = max_hands;
  return cfg;
}

}  // namespace ht_test
