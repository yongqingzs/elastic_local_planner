// SPDX-License-Identifier: Apache-2.0
// Adapted for standalone use from the upstream ROS 1 planner.
#include "elastic_local_planner/path_searching/dyn_a_star.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <queue>
#include <stdexcept>
#include <utility>

namespace elastic_local_planner
{
namespace
{

using Index = std::array<int, 3>;

Index toKey(const Eigen::Vector3i &index)
{
  return {index.x(), index.y(), index.z()};
}

struct SearchNode
{
  Index previous{};
  double cost{std::numeric_limits<double>::infinity()};
};

struct QueueEntry
{
  Index index;
  double cost;
  double estimated_total;
  bool operator<(const QueueEntry &other) const
  {
    return estimated_total > other.estimated_total;
  }
};

} // namespace

DynAStar::DynAStar(std::shared_ptr<const LocalGridMap> map, bool search_3d)
: map_(std::move(map)), search_3d_(search_3d)
{
  if (!map_)
    throw std::invalid_argument("A* requires a voxel map");
}

AStarResult DynAStar::search(const Eigen::Vector3d &start, const Eigen::Vector3d &goal,
                            bool adjust_occupied_endpoints, Deadline deadline,
                            double max_path_length)
{
  path_.clear();
  if (std::chrono::steady_clock::now() >= deadline)
    return AStarResult::NoPath;
  if (!map_->isInMap(start) || !map_->isInMap(goal))
    return AStarResult::InvalidEndpoints;

  Eigen::Vector3d first = start;
  Eigen::Vector3d last = goal;
  const double resolution = map_->getResolution();
  const Eigen::Vector3d displacement = goal - start;
  const double length = displacement.stableNorm();
  if (adjust_occupied_endpoints && length > 0.0)
  {
    const Eigen::Vector3d step = displacement / length * resolution;
    for (auto *endpoint : {&first, &last})
    {
      while (map_->getInflateOccupancy(*endpoint) == 1)
      {
        const Eigen::Vector3d next = *endpoint + (endpoint == &first ? -step : step);
        if (next == *endpoint)
          break;
        *endpoint = next;
      }
    }
  }
  if (map_->getInflateOccupancy(first) != 0 || map_->getInflateOccupancy(last) != 0)
    return AStarResult::InvalidEndpoints;
  const double direct_length = (last - first).norm();
  if (direct_length > max_path_length)
    return AStarResult::NoPath;
  if (map_->isSegmentFree(first, last))
  {
    path_ = {first, last};
    return AStarResult::Success;
  }

  const Index start_key = toKey(map_->positionToIndex(first));
  const Index goal_key = toKey(map_->positionToIndex(last));
  const Eigen::Vector2d xy = last.head<2>() - first.head<2>();
  const bool search_3d = search_3d_ || xy.norm() < resolution;
  auto position = [&](const Index &key) -> Eigen::Vector3d {
    if (key == start_key)
      return first;
    if (key == goal_key)
      return last;
    Eigen::Vector3d point = map_->indexToPosition({key[0], key[1], key[2]});
    if (!search_3d)
    {
      const double fraction = std::clamp((point.head<2>() - first.head<2>()).dot(xy) /
                                         xy.squaredNorm(), 0.0, 1.0);
      point.z() = first.z() + fraction * (last.z() - first.z());
    }
    return point;
  };

  std::map<Index, SearchNode> nodes;
  std::priority_queue<QueueEntry> open;
  nodes[start_key].cost = 0;
  open.push({start_key, 0, direct_length});

  while (!open.empty())
  {
    if (std::chrono::steady_clock::now() >= deadline)
      return AStarResult::NoPath;
    const QueueEntry current = open.top();
    open.pop();
    if (current.estimated_total > max_path_length)
      return AStarResult::NoPath;
    if (current.cost != nodes.at(current.index).cost)
      continue;
    if (current.index == goal_key)
    {
      for (Index key = goal_key; key != start_key; key = nodes.at(key).previous)
        path_.push_back(position(key));
      path_.push_back(first);
      std::reverse(path_.begin(), path_.end());
      return AStarResult::Success;
    }

    const Eigen::Vector3d from = position(current.index);
    const int vertical_steps = search_3d ? 1 : 0;
    for (int dx = -1; dx <= 1; ++dx)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dz = -vertical_steps; dz <= vertical_steps; ++dz)
        {
          if (dx == 0 && dy == 0 && dz == 0)
            continue;
          Index key{current.index[0] + dx, current.index[1] + dy, current.index[2] + dz};
          if (!map_->isIndexInMap({key[0], key[1], key[2]}))
            continue;
          if (!search_3d)
          {
            if (key[0] == goal_key[0] && key[1] == goal_key[1])
              key = goal_key;
            else
              key[2] = map_->positionToIndex(position(key)).z();
          }

          const Eigen::Vector3d to = position(key);
          const double cost = current.cost + (to - from).norm();
          const double estimate = cost + (last - to).norm();
          if (estimate > max_path_length)
            continue;
          const auto known = nodes.find(key);
          if ((known != nodes.end() && cost >= known->second.cost) ||
              !map_->isSegmentFree(from, to))
            continue;

          nodes[key] = {current.index, cost};
          open.push({key, cost, estimate});
        }
  }

  return AStarResult::NoPath;
}

} // namespace elastic_local_planner
