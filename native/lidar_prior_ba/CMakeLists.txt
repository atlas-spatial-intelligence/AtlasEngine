cmake_minimum_required(VERSION 3.16)
project(lidar_prior_ba LANGUAGES C CXX)  # C: Ceres configs may look for OpenMP_C
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# Ceres >= 2.1 with SuiteSparse (the COLMAP conda env provides it; see scripts/build_lidar_prior_ba.sh).
find_package(Ceres REQUIRED)
add_executable(lidar_prior_ba lidar_prior_ba.cc)
target_link_libraries(lidar_prior_ba Ceres::ceres)
