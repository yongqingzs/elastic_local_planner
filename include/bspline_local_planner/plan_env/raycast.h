// SPDX-License-Identifier: Apache-2.0
// Adapted for standalone use from the upstream ROS 1 planner.
#pragma once

#include <Eigen/Core>

namespace bspline_local_planner
{

// Voxel traversal in grid coordinates, including the start and end cells.
class RayCaster
{
public:
  bool setInput(const Eigen::Vector3d &start, const Eigen::Vector3d &end);
  bool step(Eigen::Vector3i &voxel);

private:
  Eigen::Vector3i current_, end_, direction_;
  Eigen::Vector3d next_crossing_, crossing_interval_;
  bool active_{false};
};

} // namespace bspline_local_planner
