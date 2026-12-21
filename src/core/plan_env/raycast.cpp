// SPDX-License-Identifier: Apache-2.0
// Adapted for standalone use from the upstream ROS 1 planner.
#include "elastic_local_planner/plan_env/raycast.h"

#include <cmath>
#include <limits>

namespace elastic_local_planner
{

bool RayCaster::setInput(const Eigen::Vector3d &start, const Eigen::Vector3d &end)
{
  active_ = false;
  const double lower = std::numeric_limits<int>::min();
  const double upper = std::numeric_limits<int>::max();
  if (!start.allFinite() || !end.allFinite() ||
      (start.array() < lower).any() || (start.array() > upper).any() ||
      (end.array() < lower).any() || (end.array() > upper).any())
    return false;

  current_ = start.array().floor().cast<int>();
  end_ = end.array().floor().cast<int>();
  for (int axis = 0; axis < 3; ++axis)
  {
    const double delta = end[axis] - start[axis];
    direction_[axis] = (delta > 0) - (delta < 0);
    crossing_interval_[axis] = std::numeric_limits<double>::infinity();
    next_crossing_[axis] = std::numeric_limits<double>::infinity();
    if (current_[axis] != end_[axis])
    {
      const double boundary = static_cast<double>(current_[axis]) + (delta > 0);
      next_crossing_[axis] = (boundary - start[axis]) / delta;
      crossing_interval_[axis] = 1.0 / std::abs(delta);
    }
  }
  return active_ = true;
}

bool RayCaster::step(Eigen::Vector3i &voxel)
{
  if (!active_)
    return false;
  voxel = current_;
  if (current_ == end_)
  {
    active_ = false;
    return true;
  }

  const double next = next_crossing_.minCoeff();
  for (int axis = 0; axis < 3; ++axis)
  {
    if (next_crossing_[axis] != next)
      continue;
    current_[axis] += direction_[axis];
    next_crossing_[axis] = current_[axis] == end_[axis]
        ? std::numeric_limits<double>::infinity()
        : next_crossing_[axis] + crossing_interval_[axis];
  }
  return true;
}

} // namespace elastic_local_planner
