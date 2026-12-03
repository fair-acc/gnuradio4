if(NOT GR_EXCEPTIONS_DISABLED) # the estimators' filter design throws on an unsupported order
  add_ut_test(qa_PowerEstimators)
  target_link_libraries(qa_PowerEstimators PRIVATE gr-electrical)
endif()
