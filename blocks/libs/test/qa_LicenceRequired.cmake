# usage: cmake -DGR4_MACROS=<GnuRadioBlockLibMacros.cmake> -P qa_LicenceRequired.cmake
# the fixture lives in the system temporary directory because the build directory may sit inside the GR4 source tree
if(DEFINED ENV{TMPDIR})
  set(tmpRoot "$ENV{TMPDIR}")
else()
  set(tmpRoot "/tmp")
endif()
string(RANDOM LENGTH 8 suffix)
set(fixture "${tmpRoot}/gr4_licence_required_${suffix}")
file(MAKE_DIRECTORY "${fixture}")
file(
  WRITE "${fixture}/CMakeLists.txt"
  "cmake_minimum_required(VERSION 3.28)
project(LicenceFixture LANGUAGES CXX)
include(\"${GR4_MACROS}\")
gr_add_block_library(FixtureBlocks MODULE fixture-module MAKE_SHARED_LIBRARY HEADERS none.hpp)
")
execute_process(COMMAND "${CMAKE_COMMAND}" -S "${fixture}" -B "${fixture}/build" RESULT_VARIABLE result
                ERROR_VARIABLE errors OUTPUT_QUIET)
file(REMOVE_RECURSE "${fixture}")
if(result EQUAL 0)
  message(FATAL_ERROR "configure of a module without LICENSE outside the GR4 tree succeeded")
endif()
if(NOT errors MATCHES "module fixture-module: LICENSE <SPDX identifier> is required")
  message(FATAL_ERROR "wrong configure error:\n${errors}")
endif()
