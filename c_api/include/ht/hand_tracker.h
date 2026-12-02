#ifndef HT_HAND_TRACKER_H
#define HT_HAND_TRACKER_H

/* Pure C ABI over ht::HandTrackerOnnx.
 *
 * Rules at this boundary:
 *   1. No C++ types cross (plain fixed-layout structs and enums only).
 *   2. No C++ exception escapes (errors return 0/NULL and write a message).
 *   3. The caller owns every output buffer.
 */

#include <stdint.h>

#if defined(_WIN32)
#  if defined(HT_BUILDING_SHARED)
#    define HT_API __declspec(dllexport)
#  else
#    define HT_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__)
#  define HT_API __attribute__((visibility("default")))
#else
#  define HT_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define HT_LANDMARK_COUNT 21

#define HT_ABI_VERSION 4
HT_API int32_t ht_abi_version(void);

typedef enum {
  HT_PIXEL_RGB8 = 0,
  HT_PIXEL_BGR8 = 1
} ht_pixel_format;

typedef enum {
  HT_HANDEDNESS_UNKNOWN = 0,
  HT_HANDEDNESS_LEFT = 1,
  HT_HANDEDNESS_RIGHT = 2
} ht_handedness;

HT_API const char* ht_handedness_name(int32_t handedness);

typedef struct {
  float x;
  float y;
} ht_point;

typedef struct {
  float x;
  float y;
  float z;
} ht_point3;

typedef struct {
  uint32_t track_id;
  int32_t handedness;
  float handedness_score;
  float presence;
  int64_t timestamp_us;
  ht_point landmarks[HT_LANDMARK_COUNT];
  float landmark_z[HT_LANDMARK_COUNT];
  ht_point3 world_landmarks[HT_LANDMARK_COUNT];
} ht_hand;

typedef struct {
  const uint8_t* data;
  int32_t width;
  int32_t height;
  int32_t stride;
  int32_t format;
} ht_image;

typedef struct ht_tracker ht_tracker;

typedef struct {
  const char* palm_model_path;
  const char* landmark_model_path;
  int32_t max_hands;
  float min_presence;
  int32_t intra_op_threads;
  int32_t redetect_interval;
  int32_t input_mirrored;
} ht_config;

HT_API void ht_config_defaults(ht_config* out);

HT_API ht_tracker* ht_tracker_create(const ht_config* config, char* error,
                                     int32_t error_capacity);

HT_API void ht_tracker_destroy(ht_tracker* tracker);

HT_API int32_t ht_tracker_process(ht_tracker* tracker, const ht_image* image,
                                  int64_t timestamp_us, ht_hand* out_hands,
                                  int32_t hand_capacity, int32_t* out_count,
                                  char* error, int32_t error_capacity);

HT_API void ht_tracker_reset(ht_tracker* tracker);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* HT_HAND_TRACKER_H */
