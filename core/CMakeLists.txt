# ht_core — ORT-free hand-tracking geometry, decoding, ROI, warp, association,
# and IHandTracker / ITimingSink interfaces.

add_library(ht_core STATIC
  src/geometry.cpp
  src/anchors.cpp
  src/palm_decode.cpp
  src/roi.cpp
  src/warp.cpp
  src/association.cpp
)

add_library(ht::core ALIAS ht_core)

target_include_directories(ht_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

ht_assert_no_forbidden_deps(ht_core)
ht_assert_does_not_link(ht_core FORBIDDEN
  ht_ort ht::ort ht_c ht::c onnxruntime::onnxruntime
)
