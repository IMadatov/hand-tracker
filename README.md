# hand-tracker

Standalone C++17 MediaPipe palm-detection + hand-landmark tracker with an
ORT-free core, an ONNX Runtime backend, and a pure C ABI shared library.

## CMake Targets

| Target | Alias | Type | Description |
|---|---|---|---|
| `ht_core` | `ht::core` | `STATIC` | ORT-free geometry, anchors, palm decode, ROI, bilinear warp, slot association, `IHandTracker`, and `ITimingSink`. |
| `ht_ort` | `ht::ort` | `STATIC` | ONNX Runtime backend (`ht::HandTrackerOnnx`), built when `HT_BUILD_ORT=ON`. |
| `ht_c` | `ht::c` | `SHARED` | Pure C ABI (`libhand_tracker`), built when `HT_BUILD_C_API=ON` and `HT_BUILD_ORT=ON`. |

### Build Options

- `HT_BUILD_ORT` (default `ON`): Fetch ONNX Runtime 1.18.1 + ONNX models and build `ht::ort`.
- `HT_BUILD_C_API` (default `ON` when top-level): Build `ht::c` (`libhand_tracker`).
- `HT_BUILD_TESTS` (default `ON` when top-level): Build unit and tracker tests.
- `HT_BUILD_TOOLS` (default `ON` when top-level): Build `validate_models`.
- `HT_BUILD_EXAMPLES` (default `OFF`): Build standalone example apps (`hand_preview` on Linux).

## Building & Testing

Full build (with ONNX Runtime, C API, tools, and tests):

```bash
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```

Pure-core build (zero ONNX Runtime or model downloads):

```bash
cmake -S . -B build-core -G Ninja -DHT_BUILD_ORT=OFF -DHT_BUILD_C_API=OFF -DHT_BUILD_TOOLS=OFF
cmake --build build-core
ctest --test-dir build-core --output-on-failure
```

## C ABI Usage

Include `ht/hand_tracker.h` and link against `libhand_tracker`:

```c
#include <ht/hand_tracker.h>

ht_config cfg;
ht_config_defaults(&cfg);
cfg.palm_model_path = "/path/to/palm_detection_mediapipe_2023feb.onnx";
cfg.landmark_model_path = "/path/to/handpose_estimation_mediapipe_2023feb.onnx";

char error[256];
ht_tracker* tracker = ht_tracker_create(&cfg, error, sizeof(error));
if (!tracker) {
  // Handle error
}

ht_image img = { rgb_pixels, width, height, width * 3, HT_PIXEL_RGB8 };
ht_hand hands[2];
int32_t count = 0;
if (ht_tracker_process(tracker, &img, timestamp_us, hands, 2, &count, error, sizeof(error))) {
  // Read hands[0..count-1]
}

ht_tracker_reset(tracker);
ht_tracker_destroy(tracker);
```

## Example Preview App (Linux)

Build and run `hand_preview` (uses Linux V4L2 + X11 and the `ht::c` shared library):

```bash
cmake -S . -B build -G Ninja -DHT_BUILD_EXAMPLES=ON
cmake --build build --target hand_preview
./build/examples/hand_preview --device /dev/video0
```

Options: `--device PATH`, `--width N`, `--height N`, `--max-hands N`, `--threads N`, `--redetect-interval N`, `--no-mirror`, `--fixture`, `--frames N`, `--headless`. Press `Esc` or `q` (or close the window) to exit.
