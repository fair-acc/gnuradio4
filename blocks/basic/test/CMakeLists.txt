add_ut_test(qa_Converter)
add_ut_test(qa_SwapEndianness)
add_ut_test(qa_Mux)
if(NOT GR_EXCEPTIONS_DISABLED) # uses the filter blocks
  add_ut_test(qa_Repeat)
endif()
add_ut_test(qa_KeepMInN)
add_ut_test(qa_StreamToTensor)
add_ut_test(qa_TensorMonitor)
if(NOT GR_EXCEPTIONS_DISABLED) # the selector throws on an invalid port map
  add_ut_test(qa_Selector)
endif()
if(NOT GR_EXCEPTIONS_DISABLED) # the noise shaping filter design throws on an unsupported order
  add_ut_test(qa_sources)
endif()
add_ut_test(qa_TagDispatch)
add_ut_test(qa_TagFilter)
if(NOT GR_EXCEPTIONS_DISABLED) # the noise shaping filter design throws on an unsupported order
  add_ut_test(qa_SpeechShapedNoise)
endif()
add_ut_test(qa_DataSink)

# the shared block library is what this test loads, and an Emscripten plugins package does not build one
if(GR_ENABLE_BLOCK_REGISTRY AND INTERNAL_ENABLE_BLOCK_PLUGINS AND TARGET gnuradio4::GrBasicBlocksShared)
  add_ut_test(qa_BasicAvailableBlocks)
  target_link_libraries(qa_BasicAvailableBlocks PRIVATE gnuradio4::GrBasicBlocksShared)
endif()
if(NOT GR_EXCEPTIONS_DISABLED) # its scenarios chart through ImChartMonitor, which throws
  add_ut_test(qa_StreamToDataSet)
endif()
add_ut_test(qa_StreamToDataSetArming)
if(NOT GR_EXCEPTIONS_DISABLED) # the block throws when its port count changes after connection
  add_ut_test(qa_SyncBlock)
endif()

message(STATUS "###Python Include Dirs: ${Python3_INCLUDE_DIRS}")
if(PYTHON_AVAILABLE AND GR_ENABLE_BLOCK_REGISTRY)
  add_ut_test(qa_PythonBlock)
endif()
