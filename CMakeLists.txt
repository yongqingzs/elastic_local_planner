cmake_minimum_required(VERSION 3.16)
project(bspline_local_planner LANGUAGES CXX)

find_package(ament_cmake REQUIRED)
find_package(eigen3_cmake_module REQUIRED)
find_package(Eigen3 REQUIRED)

add_library(bspline_local_planner_core STATIC
  src/core/bspline_opt/bspline_optimizer.cpp
  src/core/bspline_opt/gradient_descent_optimizer.cpp
  src/core/bspline_opt/uniform_bspline.cpp
  src/core/path_searching/dyn_a_star.cpp
  src/core/plan_env/local_grid_map.cpp
  src/core/plan_env/raycast.cpp
  src/core/plan_manage/planner_manager.cpp
  src/core/traj_utils/polynomial_traj.cpp
)
target_compile_features(bspline_local_planner_core PUBLIC cxx_std_17)
set_target_properties(bspline_local_planner_core PROPERTIES
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(bspline_local_planner_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>
)
target_link_libraries(bspline_local_planner_core PUBLIC Eigen3::Eigen)

install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
install(FILES LICENSE DESTINATION share/${PROJECT_NAME})
install(TARGETS bspline_local_planner_core
  EXPORT export_bspline_local_planner_core
  ARCHIVE DESTINATION lib
)
ament_export_targets(export_bspline_local_planner_core HAS_LIBRARY_TARGET)
ament_export_dependencies(eigen3_cmake_module Eigen3)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_core_planning test/test_core_planning.cpp)
  target_link_libraries(test_core_planning bspline_local_planner_core)
endif()

ament_package()
