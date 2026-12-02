add_executable(validate_models validate_models.cpp)
target_link_libraries(validate_models PRIVATE onnxruntime::onnxruntime)
target_compile_definitions(validate_models PRIVATE
  HT_PALM_MODEL_PATH="${HT_PALM_MODEL}"
  HT_LANDMARK_MODEL_PATH="${HT_LANDMARK_MODEL}"
  HT_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures"
)
