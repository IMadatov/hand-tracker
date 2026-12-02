# Fetches the official prebuilt Microsoft.ML.OnnxRuntime NuGet package and
# exposes it as the imported target onnxruntime::onnxruntime.
#
# Deliberately NOT built from source: the source build pulls in Python and
# protobuf, which keeps a clean git clone + cmake configure fast and portable.
#
# Pinned version: 1.23.2 (see docs/models.md for the full record).

if(NOT TARGET onnxruntime::onnxruntime)
  set(HT_ONNXRUNTIME_VERSION "1.23.2")

  if(HT_ONNXRUNTIME_DIR AND EXISTS "${HT_ONNXRUNTIME_DIR}/include/onnxruntime_cxx_api.h")
    # Standard ORT archive layout (<root>/include, <root>/lib).
    set(_ht_ort_include "${HT_ONNXRUNTIME_DIR}/include")
    set(_ht_ort_native_dir "${HT_ONNXRUNTIME_DIR}/lib")
  else()
    if(HT_ONNXRUNTIME_DIR AND EXISTS "${HT_ONNXRUNTIME_DIR}/build/native/include/onnxruntime_cxx_api.h")
      set(_ht_ort_root "${HT_ONNXRUNTIME_DIR}")
    else()
      include(FetchContent)

      set(_ht_ort_archive "microsoft.ml.onnxruntime.${HT_ONNXRUNTIME_VERSION}.nupkg")
      set(_ht_ort_url "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${HT_ONNXRUNTIME_VERSION}/${_ht_ort_archive}")
      # SHA256 of microsoft.ml.onnxruntime.1.23.2.nupkg (123,371,574 bytes); see docs/models.md.
      set(_ht_ort_sha256 "25fe172f7fcdf34f2b5b02c8b997f6b88abc282956849d4af4335af23d0c4e4a")

      FetchContent_Declare(
        onnxruntime_release
        URL "${_ht_ort_url}"
        URL_HASH "SHA256=${_ht_ort_sha256}"
        DOWNLOAD_NO_EXTRACT TRUE
      )
      FetchContent_MakeAvailable(onnxruntime_release)

      set(_ht_ort_root "${CMAKE_BINARY_DIR}/_deps/onnxruntime_extracted-${HT_ONNXRUNTIME_VERSION}")
      if(NOT EXISTS "${_ht_ort_root}/build/native/include/onnxruntime_cxx_api.h")
        file(MAKE_DIRECTORY "${_ht_ort_root}")
        execute_process(
          COMMAND "${CMAKE_COMMAND}" -E tar xf "${onnxruntime_release_SOURCE_DIR}/${_ht_ort_archive}"
          WORKING_DIRECTORY "${_ht_ort_root}"
          RESULT_VARIABLE _ht_ort_extract_rc
        )
        if(NOT _ht_ort_extract_rc EQUAL 0)
          message(FATAL_ERROR "Failed to extract ${_ht_ort_archive} (exit ${_ht_ort_extract_rc})")
        endif()
      endif()
    endif()

    set(_ht_ort_include "${_ht_ort_root}/build/native/include")

    string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _ht_arch)
    if(WIN32)
      if(_ht_arch MATCHES "arm64|aarch64")
        set(_ht_ort_rid "win-arm64")
      else()
        set(_ht_ort_rid "win-x64")
      endif()
    elseif(APPLE)
      if(_ht_arch MATCHES "arm64|aarch64" OR CMAKE_OSX_ARCHITECTURES MATCHES "arm64")
        set(_ht_ort_rid "osx-arm64")
      else()
        set(_ht_ort_rid "osx-x64")
      endif()
    else()
      if(_ht_arch MATCHES "arm64|aarch64")
        set(_ht_ort_rid "linux-arm64")
      else()
        set(_ht_ort_rid "linux-x64")
      endif()
    endif()

    set(_ht_ort_native_dir "${_ht_ort_root}/runtimes/${_ht_ort_rid}/native")
  endif()

  add_library(onnxruntime::onnxruntime SHARED IMPORTED GLOBAL)
  set_target_properties(onnxruntime::onnxruntime PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${_ht_ort_include}"
  )

  if(WIN32)
    set_target_properties(onnxruntime::onnxruntime PROPERTIES
      IMPORTED_LOCATION "${_ht_ort_native_dir}/onnxruntime.dll"
      IMPORTED_IMPLIB "${_ht_ort_native_dir}/onnxruntime.lib"
    )
  elseif(APPLE)
    set_target_properties(onnxruntime::onnxruntime PROPERTIES
      IMPORTED_LOCATION "${_ht_ort_native_dir}/libonnxruntime.dylib"
    )
  else()
    # The NuGet package ships libonnxruntime.so whose DT_SONAME is
    # libonnxruntime.so.1; ensure the SONAME symlink exists beside it so
    # runtime RPATH lookup succeeds.
    if(EXISTS "${_ht_ort_native_dir}/libonnxruntime.so" AND
       NOT EXISTS "${_ht_ort_native_dir}/libonnxruntime.so.1")
      file(CREATE_LINK "libonnxruntime.so"
           "${_ht_ort_native_dir}/libonnxruntime.so.1" SYMBOLIC)
    endif()
    set_target_properties(onnxruntime::onnxruntime PROPERTIES
      IMPORTED_LOCATION "${_ht_ort_native_dir}/libonnxruntime.so"
      IMPORTED_SONAME "libonnxruntime.so.1"
    )
  endif()
endif()
