add_library(gr-fourier INTERFACE)
add_library(gnuradio4::gr-fourier ALIAS gr-fourier)
target_link_libraries(gr-fourier INTERFACE gnuradio4::gnuradio-core gnuradio4::gnuradio-algorithm)
target_include_directories(gr-fourier INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/>
                                                $<INSTALL_INTERFACE:include/>)
install(TARGETS gr-fourier EXPORT gnuradio4Targets)
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/gnuradio-4.0/fourier"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/gnuradio-4.0")

gr_add_block_library(
  GrFourierBlocks
  MODULE gr-fourier
  MAKE_SHARED_LIBRARY MAKE_PLUGIN
  HEADERS include/gnuradio-4.0/fourier/STFT.hpp include/gnuradio-4.0/fourier/fft.hpp
          include/gnuradio-4.0/fourier/PeakDetector.hpp
  LINK_LIBRARIES gnuradio4::gr-basic gr-fourier)

# the tests use the header-only interface target, not the shared block library, so they must build wherever testing is
# on -- including a SYCL configuration, which is BUILD_SHARED_LIBS=OFF and so has no `...Shared` target. Gating them on
# it meant any device case was only ever compiled where SYCL was absent, and a device case that always skips asserts
# nothing at all.
if(ENABLE_TESTING)
  add_subdirectory(test)
endif()

if(ENABLE_EXAMPLES)
  add_subdirectory(src)
endif()

if(ENABLE_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()
