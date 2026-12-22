// SPDX-License-Identifier: Apache-2.0
// Adapted for standalone use from the upstream ROS 1 planner.
#pragma once

#include <chrono>
#include <cstdint>

#include "elastic_local_planner/bspline_opt/uniform_bspline.h"
#include "elastic_local_planner/traj_utils/polynomial_traj.h"

namespace elastic_local_planner
{

struct PlanParameters
{
  double max_velocity{1.0};
  double max_acceleration{2.0};
  double control_point_spacing{0.2};
  bool search_3d{false};
  int optimization_iterations{200};
  double traversability_cost_weight{0.0};
  double footprint_length{0.0};
  double footprint_width{0.0};
  double footprint_clearance{0.08};
};

struct GlobalTrajData
{
  PolynomialTraj position;
  double duration{0.0};
};

struct LocalTrajData
{
  UniformBspline position;
  UniformBspline velocity;
  UniformBspline acceleration;
  double duration{0.0};
  std::uint64_t id{0};
  std::chrono::steady_clock::time_point start_time;
};

} // namespace elastic_local_planner
