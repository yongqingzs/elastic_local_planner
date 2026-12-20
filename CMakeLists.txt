cmake_minimum_required(VERSION 3.16)
project(bspline_local_planner LANGUAGES CXX)

find_package(ament_cmake REQUIRED)
find_package(eigen3_cmake_module REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(rclcpp REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(example_interfaces REQUIRED)
find_package(inspection_interfaces REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(nlohmann_json REQUIRED)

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

add_library(bspline_local_planner_path_adapter STATIC
  src/node/event_path_state.cpp
  src/node/path_adapter.cpp
)
set_target_properties(bspline_local_planner_path_adapter PROPERTIES
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
)
target_link_libraries(bspline_local_planner_path_adapter PUBLIC bspline_local_planner_core)
ament_target_dependencies(bspline_local_planner_path_adapter PUBLIC
  diagnostic_msgs geometry_msgs nav_msgs sensor_msgs std_msgs
)

add_executable(bspline_local_planner_node src/node/planner_node.cpp)
set_target_properties(bspline_local_planner_node PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(bspline_local_planner_node
  bspline_local_planner_path_adapter nlohmann_json::nlohmann_json)
ament_target_dependencies(bspline_local_planner_node
  rclcpp example_interfaces inspection_interfaces rcl_interfaces)

install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})
install(FILES LICENSE DESTINATION share/${PROJECT_NAME})
install(TARGETS bspline_local_planner_node DESTINATION lib/${PROJECT_NAME})
install(TARGETS bspline_local_planner_core bspline_local_planner_path_adapter
  EXPORT export_bspline_local_planner_core
  ARCHIVE DESTINATION lib
)
ament_export_targets(export_bspline_local_planner_core HAS_LIBRARY_TARGET)
ament_export_dependencies(
  eigen3_cmake_module Eigen3 diagnostic_msgs geometry_msgs nav_msgs sensor_msgs std_msgs
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_core_planning test/test_core_planning.cpp)
  target_link_libraries(test_core_planning bspline_local_planner_core)

  ament_add_gtest(test_path_adapter test/test_path_adapter.cpp)
  target_link_libraries(test_path_adapter bspline_local_planner_path_adapter)

  find_package(launch_testing_ament_cmake REQUIRED)
  add_launch_test(test/test_planner_node_smoke.py TIMEOUT 45)
endif()

ament_package()
