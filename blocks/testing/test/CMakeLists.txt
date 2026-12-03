add_ut_test(qa_NullSources)
if(NOT GR_EXCEPTIONS_DISABLED) # the monitor throws when its output file does not open
  add_ut_test(qa_PerformanceMonitor)
endif()
if(NOT GR_EXCEPTIONS_DISABLED) # charts through ImChartMonitor, which throws
  add_ut_test(qa_UI_Integration)
endif()
add_ut_test(qa_TestSpectrumGenerator)
add_ut_test(qa_SyntheticPeakSpectrum)
add_ut_test(qa_ExampleRun)
target_link_libraries(qa_ExampleRun PRIVATE gr-testing)
add_ut_test(qa_ArraySweep)
target_link_libraries(qa_ArraySweep PRIVATE gr-testing)
