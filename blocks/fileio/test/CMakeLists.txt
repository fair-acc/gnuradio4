add_ut_test(qa_BasicFileIo)
target_link_libraries(qa_BasicFileIo PRIVATE httplib::httplib)
add_ut_test(qa_WavFile)
target_link_libraries(
  qa_WavFile
  PRIVATE gr-fileio
          gr-basic
          gr-trigger
          gr-testing
          httplib::httplib)
