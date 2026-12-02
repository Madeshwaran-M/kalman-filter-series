cmake_minimum_required(VERSION 3.16)
project(kalman_filter_series LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# Header-only filter library.
add_library(kf INTERFACE)
target_include_directories(kf INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/chapters)
target_link_libraries(kf INTERFACE Eigen3::Eigen)
if(MSVC)
  target_compile_options(kf INTERFACE /W4 /permissive- /bigobj)
else()
  target_compile_options(kf INTERFACE -Wall -Wextra -Wpedantic)
endif()

# One executable per chapter.
set(CHAPTERS
  01_linear_kf_1d
  02_kf_2d_const_accel
  03_ekf_range_bearing
  04_ekf_pendulum
  05_ukf_pendulum
  06_eskf_imu_gps)
foreach(ch ${CHAPTERS})
  string(SUBSTRING ${ch} 0 2 num)
  add_executable(ch${num} chapters/${ch}/main.cpp)
  target_link_libraries(ch${num} PRIVATE kf)
endforeach()

# Unit and consistency tests.
include(CTest)
if(BUILD_TESTING)
  add_subdirectory(tests)
endif()
