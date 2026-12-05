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
if(GR_EXCEPTIONS_DISABLED)
  # modules whose blocks report errors by throwing are left out of a build without exceptions
  list(
    REMOVE_ITEM
    GR_BLOCK_MODULES
    audio
    localisation
    beamforming
    fileio
    filter
    fourier
    http
    math
    onnx
    sdr)
endif()
foreach(module IN LISTS GR_BLOCK_MODULES)
  add_subdirectory(${module})
endforeach()

# shared library that contains all registered blocks
add_subdirectory(libs)
