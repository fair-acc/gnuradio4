if(NOT GR_EXCEPTIONS_DISABLED) # uses the math blocks
  add_ut_test(qa_Digital)
  target_link_libraries(qa_Digital PRIVATE gr-digital gr-math gr-testing)
endif()
