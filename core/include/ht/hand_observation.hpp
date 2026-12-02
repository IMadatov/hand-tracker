#pragma once

#include <array>
#include <cstdint>

#include "ht/geometry.hpp"

namespace ht {

// Which hand a track is believed to be, as reported by the landmark model.
enum class Handedness { Unknown, Left, Right };

// A single hand's tracked state at one point in time. All 2D landmark
// coordinates are normalized to the full frame, in the same sense as Point2.
// `landmark_z` carries relative depth scaled to frame width (< 0 = closer to
// the camera, origin near wrist), and `world_landmarks` carries 3D metric
// coordinates in meters rotated into frame orientation (origin at palm center).
struct HandObservation {
  std::uint32_t track_id;
  Handedness handedness;
  float handedness_score;
  float presence;
  std::array<Point2, 21> landmarks;
  std::array<float, 21> landmark_z{};
  std::array<Point3, 21> world_landmarks{};
  std::int64_t timestamp_us;
};

}  // namespace ht
