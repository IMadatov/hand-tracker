# Layering enforcement. The module boundaries in this project are checked by
# the build, not described in a comment, because a comment cannot fail.
#
# The dependency order is one-directional:
#
#   ht_core  <-  ht_ort  <-  ht_c
#
# Arrows point from the dependency to the dependant: ht_ort may use ht_core,
# never the reverse. The functions below register portability and direction
# checks that run at the bottom of the top-level CMakeLists.txt.

# _ht_link_closure(<target> <out_var>)
#
# Collects every entry reachable from <target>'s LINK_LIBRARIES and
# INTERFACE_LINK_LIBRARIES, transitively, into <out_var>.
#
# Recursion only descends into entries that are real CMake targets; plain
# library names, absolute paths and generator expressions are collected as
# text and not followed.
function(_ht_link_closure target out_var)
  set(_ht_found "")
  set(_ht_queue "${target}")
  set(_ht_visited "")

  while(_ht_queue)
    list(POP_FRONT _ht_queue _ht_current)

    if(_ht_current IN_LIST _ht_visited)
      continue()
    endif()
    list(APPEND _ht_visited "${_ht_current}")

    if(NOT TARGET ${_ht_current})
      continue()
    endif()

    foreach(_ht_prop LINK_LIBRARIES INTERFACE_LINK_LIBRARIES)
      get_target_property(_ht_libs ${_ht_current} ${_ht_prop})
      if(_ht_libs)
        foreach(_ht_lib ${_ht_libs})
          list(APPEND _ht_found "${_ht_lib}")
          list(APPEND _ht_queue "${_ht_lib}")
        endforeach()
      endif()
    endforeach()
  endwhile()

  if(_ht_found)
    list(REMOVE_DUPLICATES _ht_found)
  endif()
  set(${out_var} "${_ht_found}" PARENT_SCOPE)
endfunction()

function(_ht_check_no_forbidden_deps target)
  set(_ht_forbidden_patterns "opencv" "x11" "xtst")

  _ht_link_closure(${target} _ht_closure)

  foreach(_ht_lib ${_ht_closure})
    string(TOLOWER "${_ht_lib}" _ht_lib_lower)
    foreach(_ht_pattern ${_ht_forbidden_patterns})
      if(_ht_lib_lower MATCHES "${_ht_pattern}")
        message(FATAL_ERROR
          "ht_assert_no_forbidden_deps: target '${target}' links forbidden "
          "dependency '${_ht_lib}' (matched pattern '${_ht_pattern}'), "
          "directly or transitively. Targets in hand-tracker must not link "
          "OpenCV, X11 or Xtst.")
      endif()
    endforeach()
  endforeach()
endfunction()

function(_ht_check_does_not_link target)
  _ht_link_closure(${target} _ht_closure)

  foreach(_ht_lib ${_ht_closure})
    foreach(_ht_bad ${ARGN})
      if(_ht_lib STREQUAL _ht_bad)
        message(FATAL_ERROR
          "ht_assert_does_not_link: target '${target}' links '${_ht_bad}', "
          "directly or transitively. That inverts the project's dependency "
          "order -- see cmake/HtLayerChecks.cmake for the layer diagram.")
      endif()
    endforeach()
  endforeach()
endfunction()

# ht_assert_no_forbidden_deps(<target>)
#
# Asserts that <target> links no OpenCV, X11 or Xtst, directly or
# transitively.
function(ht_assert_no_forbidden_deps target)
  set_property(GLOBAL APPEND PROPERTY HT_PORTABILITY_CHECKS "${target}")
endfunction()

# ht_assert_does_not_link(<target> FORBIDDEN <names...>)
#
# Asserts that <target> links none of <names>, directly or transitively.
function(ht_assert_does_not_link target)
  cmake_parse_arguments(HT_ADNL "" "" "FORBIDDEN" ${ARGN})

  if(NOT HT_ADNL_FORBIDDEN)
    message(FATAL_ERROR
      "ht_assert_does_not_link(${target}): FORBIDDEN list is empty, so this "
      "call asserts nothing. Pass the targets ${target} must not link.")
  endif()

  set_property(GLOBAL APPEND PROPERTY HT_DIRECTION_CHECKS "${target}")
  set_property(GLOBAL PROPERTY HT_DIRECTION_FORBIDDEN_${target}
    "${HT_ADNL_FORBIDDEN}")
endfunction()

# ht_run_layer_checks()
#
# Runs every assertion registered above. Call this ONCE, at the bottom of the
# top-level CMakeLists, after all add_subdirectory calls.
function(ht_run_layer_checks)
  get_property(_ht_portability GLOBAL PROPERTY HT_PORTABILITY_CHECKS)
  foreach(_ht_target ${_ht_portability})
    _ht_check_no_forbidden_deps("${_ht_target}")
  endforeach()

  get_property(_ht_direction GLOBAL PROPERTY HT_DIRECTION_CHECKS)
  foreach(_ht_target ${_ht_direction})
    get_property(_ht_forbidden GLOBAL PROPERTY
      HT_DIRECTION_FORBIDDEN_${_ht_target})
    _ht_check_does_not_link("${_ht_target}" ${_ht_forbidden})
  endforeach()

  list(LENGTH _ht_portability _ht_n_portability)
  list(LENGTH _ht_direction _ht_n_direction)
  message(STATUS
    "Layer checks passed: ${_ht_n_portability} portability, "
    "${_ht_n_direction} direction")
endfunction()
