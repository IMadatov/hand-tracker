# ht_c — pure C ABI shared library over ht::HandTrackerOnnx.

add_library(ht_c SHARED src/hand_tracker_c.cpp)
add_library(ht::c ALIAS ht_c)

set_target_properties(ht_c PROPERTIES
  OUTPUT_NAME hand_tracker
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)

target_include_directories(ht_c PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# PRIVATE so no ONNX Runtime or C++ headers/targets leak to C consumers.
target_link_libraries(ht_c PRIVATE ht_ort)

target_compile_definitions(ht_c PRIVATE HT_BUILDING_SHARED)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_options(ht_c PRIVATE
    "LINKER:--exclude-libs,ALL"
    "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/hand_tracker.map"
  )
endif()

ht_assert_no_forbidden_deps(ht_c)
