// SPDX-License-Identifier: Apache-2.0
// Adapted for standalone use from the upstream ROS 1 planner.
#pragma once

#include <chrono>
#include <limits>
#include <memory>
#include <vector>

#include "elastic_local_planner/plan_env/local_grid_map.hpp"

namespace elastic_local_planner
{

enum class AStarResult { Success, InvalidEndpoints, NoPath };

class DynAStar
{
public:
  using Deadline = std::chrono::steady_clock::time_point;

  // By default, search in XY with Z interpolated from the endpoints.
  explicit DynAStar(std::shared_ptr<const LocalGridMap> map, bool search_3d = false);

  // Rebound can ask to extend a segment out of occupied endpoint cells.
  AStarResult search(const Eigen::Vector3d &start, const Eigen::Vector3d &goal,
                     bool adjust_occupied_endpoints = false, Deadline deadline = Deadline::max(),
                     double max_path_length = std::numeric_limits<double>::infinity());
  const std::vector<Eigen::Vector3d> &getPath() const { return path_; }

private:
  std::shared_ptr<const LocalGridMap> map_;
  bool search_3d_;
  std::vector<Eigen::Vector3d> path_;
};

} // namespace elastic_local_planner
