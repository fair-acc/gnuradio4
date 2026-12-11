set(GR_BLOCK_MODULES
    analog
    audio
    localisation
    beamforming
    common
    basic
    digital
    electrical
    fileio
    filter
    fourier
    http
    math
    measurement
    onnx
    sdr
    testing
    timing
    trigger)
if(NOT GR_ENABLE_EXCEPTIONS)
  list(REMOVE_ITEM GR_BLOCK_MODULES onnx sdr)
endif()
foreach(module IN LISTS GR_BLOCK_MODULES)
  add_subdirectory(${module})
endforeach()

# shared library that contains all registered blocks
add_subdirectory(libs)
