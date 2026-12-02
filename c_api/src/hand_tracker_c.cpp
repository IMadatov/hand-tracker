#include "ht/hand_tracker.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "ht/hand_observation.hpp"
#include "ht/hand_tracker.hpp"
#include "ht/hand_tracker_onnx.hpp"
#include "ht/image_view.hpp"

namespace {

static_assert(static_cast<int>(ht::PixelFormat::Rgb8) == HT_PIXEL_RGB8,
              "ABI: PixelFormat::Rgb8");
static_assert(static_cast<int>(ht::PixelFormat::Bgr8) == HT_PIXEL_BGR8,
              "ABI: PixelFormat::Bgr8");

static_assert(static_cast<int>(ht::Handedness::Unknown) ==
                  HT_HANDEDNESS_UNKNOWN,
              "ABI: Handedness::Unknown");
static_assert(static_cast<int>(ht::Handedness::Left) == HT_HANDEDNESS_LEFT,
              "ABI: Handedness::Left");
static_assert(static_cast<int>(ht::Handedness::Right) == HT_HANDEDNESS_RIGHT,
              "ABI: Handedness::Right");

static_assert(std::tuple_size<decltype(ht::HandObservation::landmarks)>::value ==
                  HT_LANDMARK_COUNT,
              "ABI: HandObservation::landmarks size");
static_assert(std::tuple_size<decltype(ht::HandObservation::landmark_z)>::value ==
                  HT_LANDMARK_COUNT,
              "ABI: HandObservation::landmark_z size");
static_assert(
    std::tuple_size<decltype(ht::HandObservation::world_landmarks)>::value ==
        HT_LANDMARK_COUNT,
    "ABI: HandObservation::world_landmarks size");

void WriteError(const std::string& message, char* out, int32_t capacity) {
  if (out == nullptr || capacity <= 0) return;
  const std::size_t room = static_cast<std::size_t>(capacity) - 1;
  const std::size_t n = std::min(room, message.size());
  if (n > 0) std::memcpy(out, message.data(), n);
  out[n] = '\0';
}

bool ValidateImage(const ht_image* image, std::string& error) {
  if (image == nullptr) {
    error = "image must not be null";
    return false;
  }
  if (image->data == nullptr) {
    error = "image->data must not be null";
    return false;
  }
  if (image->width <= 0 || image->height <= 0) {
    error = "image dimensions must be positive";
    return false;
  }
  const int64_t min_stride = static_cast<int64_t>(image->width) * 3;
  if (static_cast<int64_t>(image->stride) < min_stride) {
    error = "image->stride must be >= width * 3";
    return false;
  }
  if (image->format != HT_PIXEL_RGB8 && image->format != HT_PIXEL_BGR8) {
    error = "unsupported image->format";
    return false;
  }
  return true;
}

}  // namespace

struct ht_tracker {
  std::unique_ptr<ht::HandTrackerOnnx> tracker;
  std::vector<ht::HandObservation> scratch_;
};

extern "C" {

int32_t ht_abi_version(void) { return HT_ABI_VERSION; }

const char* ht_handedness_name(int32_t handedness) {
  switch (handedness) {
    case HT_HANDEDNESS_LEFT:
      return "left";
    case HT_HANDEDNESS_RIGHT:
      return "right";
    default:
      return "unknown";
  }
}

void ht_config_defaults(ht_config* out) {
  if (out == nullptr) return;
  ht_config defaults{};
  defaults.palm_model_path = nullptr;
  defaults.landmark_model_path = nullptr;
  defaults.max_hands = 2;
  defaults.min_presence = 0.5f;
  defaults.intra_op_threads = 1;
  defaults.redetect_interval = 1;
  defaults.input_mirrored = 0;
  *out = defaults;
}

ht_tracker* ht_tracker_create(const ht_config* config, char* error,
                              int32_t error_capacity) {
  if (config == nullptr) {
    WriteError("config must not be null", error, error_capacity);
    return nullptr;
  }
  if (config->palm_model_path == nullptr || config->palm_model_path[0] == '\0') {
    WriteError("palm_model_path must not be null or empty", error,
               error_capacity);
    return nullptr;
  }
  if (config->landmark_model_path == nullptr ||
      config->landmark_model_path[0] == '\0') {
    WriteError("landmark_model_path must not be null or empty", error,
               error_capacity);
    return nullptr;
  }

  try {
    ht::HandTrackerConfig cfg;
    cfg.palm_model_path = config->palm_model_path;
    cfg.landmark_model_path = config->landmark_model_path;
    cfg.max_hands = config->max_hands;
    cfg.min_presence = config->min_presence;
    cfg.intra_op_threads = config->intra_op_threads;
    cfg.redetect_interval = config->redetect_interval;
    cfg.input_mirrored = (config->input_mirrored != 0);

    auto handle = std::make_unique<ht_tracker>();
    handle->tracker = std::make_unique<ht::HandTrackerOnnx>(cfg);
    WriteError("", error, error_capacity);
    return handle.release();
  } catch (const std::exception& e) {
    WriteError(e.what(), error, error_capacity);
    return nullptr;
  } catch (...) {
    WriteError("unknown failure creating hand tracker", error, error_capacity);
    return nullptr;
  }
}

void ht_tracker_destroy(ht_tracker* tracker) { delete tracker; }

int32_t ht_tracker_process(ht_tracker* tracker, const ht_image* image,
                           int64_t timestamp_us, ht_hand* out_hands,
                           int32_t hand_capacity, int32_t* out_count,
                           char* error, int32_t error_capacity) {
  if (out_count != nullptr) *out_count = 0;

  if (tracker == nullptr || !tracker->tracker) {
    WriteError("tracker must not be null", error, error_capacity);
    return 0;
  }
  if (out_count == nullptr) {
    WriteError("out_count must not be null", error, error_capacity);
    return 0;
  }
  if (hand_capacity < 0) {
    WriteError("hand_capacity must be >= 0", error, error_capacity);
    return 0;
  }
  if (hand_capacity > 0 && out_hands == nullptr) {
    WriteError("out_hands must not be null when hand_capacity > 0", error,
               error_capacity);
    return 0;
  }

  std::string img_error;
  if (!ValidateImage(image, img_error)) {
    WriteError(img_error, error, error_capacity);
    return 0;
  }

  try {
    ht::ImageView view{};
    view.data = image->data;
    view.width = image->width;
    view.height = image->height;
    view.stride = image->stride;
    view.format = static_cast<ht::PixelFormat>(image->format);

    tracker->tracker->Process(view, timestamp_us, tracker->scratch_);

    const std::size_t n = std::min(static_cast<std::size_t>(hand_capacity),
                                   tracker->scratch_.size());
    for (std::size_t i = 0; i < n; ++i) {
      const ht::HandObservation& src = tracker->scratch_[i];
      ht_hand& dst = out_hands[i];
      dst.track_id = src.track_id;
      dst.handedness = static_cast<int32_t>(src.handedness);
      dst.handedness_score = src.handedness_score;
      dst.presence = src.presence;
      dst.timestamp_us = src.timestamp_us;
      for (std::size_t k = 0; k < HT_LANDMARK_COUNT; ++k) {
        dst.landmarks[k] = ht_point{src.landmarks[k].x, src.landmarks[k].y};
        dst.landmark_z[k] = src.landmark_z[k];
        dst.world_landmarks[k] = ht_point3{src.world_landmarks[k].x,
                                           src.world_landmarks[k].y,
                                           src.world_landmarks[k].z};
      }
    }

    *out_count = static_cast<int32_t>(n);
    WriteError("", error, error_capacity);
    return 1;
  } catch (const std::exception& e) {
    *out_count = 0;
    WriteError(e.what(), error, error_capacity);
    return 0;
  } catch (...) {
    *out_count = 0;
    WriteError("unknown failure processing frame", error, error_capacity);
    return 0;
  }
}

void ht_tracker_reset(ht_tracker* tracker) {
  if (tracker == nullptr || !tracker->tracker) return;
  try {
    tracker->tracker->Reset();
  } catch (...) {
    // Never let a C++ exception cross the C ABI boundary.
  }
}

}  // extern "C"
