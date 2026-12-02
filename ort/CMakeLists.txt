# ht_ort — ONNX Runtime backend implementing ht::IHandTracker.

add_library(ht_ort STATIC
  src/hand_tracker_onnx.cpp
)

add_library(ht::ort ALIAS ht_ort)

target_include_directories(ht_ort PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(ht_ort PUBLIC
  ht_core
  onnxruntime::onnxruntime
)

ht_assert_no_forbidden_deps(ht_ort)
ht_assert_does_not_link(ht_ort FORBIDDEN
  ht_c ht::c
)
