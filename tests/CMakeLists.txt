include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
  URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

include(GoogleTest)

function(ht_add_test name)
  cmake_parse_arguments(HT_ADD_TEST "" "" "LIBS" ${ARGN})
  add_executable(${name} ${HT_ADD_TEST_UNPARSED_ARGUMENTS})
  target_link_libraries(${name} PRIVATE GTest::gtest_main ${HT_ADD_TEST_LIBS})
  gtest_discover_tests(${name})
endfunction()

# ht::core — ORT-free unit tests.
ht_add_test(test_geometry test_geometry.cpp LIBS ht::core)
ht_add_test(test_warp test_warp.cpp LIBS ht::core)
ht_add_test(test_anchors test_anchors.cpp LIBS ht::core)
ht_add_test(test_palm_decode test_palm_decode.cpp LIBS ht::core)
ht_add_test(test_roi test_roi.cpp LIBS ht::core)
ht_add_test(test_association test_association.cpp LIBS ht::core)

# ht::ort — ONNX Runtime tracker tests.
if(HT_BUILD_ORT)
  ht_add_test(test_hand_tracker test_hand_tracker.cpp LIBS ht::ort)
  target_compile_definitions(test_hand_tracker PRIVATE
    HT_PALM_MODEL_PATH="${HT_PALM_MODEL}"
    HT_LANDMARK_MODEL_PATH="${HT_LANDMARK_MODEL}"
    HT_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures"
  )
  target_include_directories(test_hand_tracker PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

  ht_add_test(test_hand_tracker_two test_hand_tracker_two.cpp LIBS ht::ort)
  target_compile_definitions(test_hand_tracker_two PRIVATE
    HT_PALM_MODEL_PATH="${HT_PALM_MODEL}"
    HT_LANDMARK_MODEL_PATH="${HT_LANDMARK_MODEL}"
    HT_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures"
  )
  target_include_directories(test_hand_tracker_two PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()
