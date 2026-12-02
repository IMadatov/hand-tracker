cmake_minimum_required(VERSION 3.28)

project(hand_tracker LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(HT_BUILD_ORT "Build the ONNX Runtime backend (ht::ort)" ON)
option(HT_BUILD_C_API "Build the C ABI shared library (libhand_tracker)" ${PROJECT_IS_TOP_LEVEL})
option(HT_BUILD_TESTS "Build unit and tracker tests" ${PROJECT_IS_TOP_LEVEL})
option(HT_BUILD_TOOLS "Build standalone tools (validate_models)" ${PROJECT_IS_TOP_LEVEL})
option(HT_BUILD_EXAMPLES "Build example apps" OFF)

include(cmake/HtLayerChecks.cmake)

if(HT_BUILD_ORT)
  include(cmake/FetchOnnxRuntime.cmake)
  include(cmake/FetchModels.cmake)
endif()

add_subdirectory(core)

if(HT_BUILD_ORT)
  add_subdirectory(ort)
endif()

# Position-independent code per-target on the static libraries that link into
# the shared C ABI library (ht_c), rather than globally.
foreach(ht_pic_target ht_core ht_ort)
  if(TARGET ${ht_pic_target})
    set_property(TARGET ${ht_pic_target} PROPERTY POSITION_INDEPENDENT_CODE ON)
  endif()
endforeach()

if(HT_BUILD_C_API AND HT_BUILD_ORT)
  add_subdirectory(c_api)
endif()

if(HT_BUILD_TOOLS AND HT_BUILD_ORT)
  add_subdirectory(tools)
endif()

if(HT_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(HT_BUILD_EXAMPLES AND HT_BUILD_C_API AND HT_BUILD_ORT)
  add_subdirectory(examples)
endif()

# Last, deliberately: runs all assertions registered via ht_assert_* once the
# link graph is final.
ht_run_layer_checks()
