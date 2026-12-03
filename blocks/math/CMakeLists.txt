add_library(gr-math INTERFACE)
add_library(gnuradio4::gr-math ALIAS gr-math)
target_link_libraries(gr-math INTERFACE gnuradio4::gnuradio-core gnuradio4::gnuradio-algorithm
                                        gnuradio4::gnuradio-expression)
target_include_directories(gr-math INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/>
                                             $<INSTALL_INTERFACE:include/>)
install(TARGETS gr-math EXPORT gnuradio4Targets)
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/gnuradio-4.0/math"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/gnuradio-4.0")

gr_add_block_library(
  GrMathBlocks
  MAKE_SHARED_LIBRARY MAKE_PLUGIN
  HEADERS include/gnuradio-4.0/math/Argmax.hpp
          include/gnuradio-4.0/math/Comparator.hpp
          include/gnuradio-4.0/math/ExpressionBlocks.hpp
          include/gnuradio-4.0/math/Histogram.hpp
          include/gnuradio-4.0/math/Math.hpp
          include/gnuradio-4.0/math/MultiplyByMatrix.hpp
          include/gnuradio-4.0/math/RepackBits.hpp
          include/gnuradio-4.0/math/Rotator.hpp
          include/gnuradio-4.0/math/TensorPeakFinder.hpp
  LINK_LIBRARIES gr-math)

# the tests use the header-only interface target, not the shared block library, so they must build wherever testing is
# on -- including a SYCL configuration, which is BUILD_SHARED_LIBS=OFF and so has no `...Shared` target. Gating them on
# it meant any device case was only ever compiled where SYCL was absent, and a device case that always skips asserts
# nothing at all.
if(ENABLE_TESTING)
  add_subdirectory(test)
endif()

if(ENABLE_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()
