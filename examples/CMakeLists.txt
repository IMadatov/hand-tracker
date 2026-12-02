if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  find_package(X11 REQUIRED)

  add_executable(hand_preview hand_preview.cpp)
  target_link_libraries(hand_preview PRIVATE ht::c X11::X11)
  target_compile_definitions(hand_preview PRIVATE
    HT_PALM_MODEL_PATH="${HT_PALM_MODEL}"
    HT_LANDMARK_MODEL_PATH="${HT_LANDMARK_MODEL}"
    HT_FIXTURE_DIR="${CMAKE_SOURCE_DIR}/tests/fixtures"
  )
endif()
