set(TESTS
  test_stats
  test_quaternion
  test_jacobians
  test_filters
  test_consistency_ch01
  test_consistency_ch02
  test_consistency_ch03
  test_consistency_ch04
  test_consistency_ch05
  test_consistency_ch06)

foreach(t ${TESTS})
  add_executable(${t} ${t}.cpp)
  target_link_libraries(${t} PRIVATE kf)
  target_include_directories(${t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME ${t} COMMAND ${t})
endforeach()
