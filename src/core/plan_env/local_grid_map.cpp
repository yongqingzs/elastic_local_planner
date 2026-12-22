// SPDX-License-Identifier: Apache-2.0
// Adapted for standalone use from the upstream ROS 1 planner.
#include "elastic_local_planner/plan_env/local_grid_map.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "elastic_local_planner/plan_env/raycast.h"

namespace elastic_local_planner
{

LocalGridMap::LocalGridMap(const GridMapParameters &parameters)
: parameters_(parameters)
{
  const auto &p = parameters_;
  if (!p.min_bound.allFinite() || !p.max_bound.allFinite() ||
      (p.max_bound.array() <= p.min_bound.array()).any() ||
      !std::isfinite(p.resolution) || p.resolution <= 0 ||
      !std::isfinite(p.robot_radius) || p.robot_radius < 0 ||
      !std::isfinite(p.robot_min_height) || p.robot_min_height > 0 ||
      !std::isfinite(p.robot_max_height) || p.robot_max_height < 0)
    throw std::invalid_argument("Invalid voxel map bounds, resolution or robot dimensions");

  const Eigen::Array3d cells = ((p.max_bound - p.min_bound) / p.resolution).array().ceil();
  if (!cells.isFinite().all() || (cells < 1).any() ||
      (cells >= std::numeric_limits<int>::max()).any())
    throw std::invalid_argument("Invalid voxel map dimensions");
  dimensions_ = cells.cast<int>();
  std::size_t total = 1;
  for (int axis = 0; axis < 3; ++axis)
  {
    if (inflation_counts_.max_size() / total < static_cast<std::size_t>(dimensions_[axis]))
      throw std::length_error("Voxel map dimensions exceed storage limits");
    total *= dimensions_[axis];
  }
  inflation_counts_.resize(total, 0);
  occupied_grid_.resize(total, 0);
  soft_costs_.resize(total, 0.0);

  const double radius_cells = p.robot_radius / p.resolution;
  const double horizontal_extent = p.robot_radius > 0 ? std::ceil(radius_cells) + 1.0 : 0.0;
  const int x_extent = std::min(horizontal_extent, static_cast<double>(dimensions_.x() - 1));
  const int y_extent = std::min(horizontal_extent, static_cast<double>(dimensions_.y() - 1));
  const int below = std::min(std::ceil(p.robot_max_height / p.resolution),
                             static_cast<double>(dimensions_.z() - 1));
  const int above = std::min(std::ceil(-p.robot_min_height / p.resolution),
                             static_cast<double>(dimensions_.z() - 1));
  // Use the minimum separation between the voxel footprints so inflation
  // covers robot positions throughout a cell. In Z, reflect the robot extent
  // about its reference position to get the range of colliding positions.
  for (int x = -x_extent; x <= x_extent; ++x)
    for (int y = -y_extent; y <= y_extent; ++y)
      if (std::hypot(std::max(0, std::abs(x) - 1), std::max(0, std::abs(y) - 1)) <= radius_cells)
        for (int z = -below; z <= above; ++z)
          inflation_offsets_.emplace_back(x, y, z);
}

bool LocalGridMap::isInMap(const Eigen::Vector3d &position) const
{
  return position.allFinite() && (position.array() >= parameters_.min_bound.array()).all() &&
         (position.array() < parameters_.max_bound.array()).all();
}

Eigen::Vector3i LocalGridMap::positionToIndex(const Eigen::Vector3d &position) const
{
  return (((position - parameters_.min_bound) / getResolution()).array().floor().cast<int>())
      .matrix().cwiseMin(dimensions_ - Eigen::Vector3i::Ones());
}

Eigen::Vector3d LocalGridMap::indexToPosition(const Eigen::Vector3i &index) const
{
  const Eigen::Vector3d lower = parameters_.min_bound + index.cast<double>() * getResolution();
  const Eigen::Vector3d upper = (lower.array() + getResolution()).matrix().cwiseMin(parameters_.max_bound);
  return lower + (upper - lower) * 0.5;
}

bool LocalGridMap::isIndexInMap(const Eigen::Vector3i &index) const
{
  return (index.array() >= 0).all() && (index.array() < dimensions_.array()).all();
}

std::size_t LocalGridMap::address(const Eigen::Vector3i &index) const
{
  return (static_cast<std::size_t>(index.x()) * dimensions_.y() + index.y()) *
         dimensions_.z() + index.z();
}

Eigen::Vector3i LocalGridMap::indexFromAddress(std::size_t cell) const
{
  const int z = cell % dimensions_.z();
  cell /= dimensions_.z();
  return {static_cast<int>(cell / dimensions_.y()), static_cast<int>(cell % dimensions_.y()), z};
}

int LocalGridMap::getOccupancy(const Eigen::Vector3d &position) const
{
  return isInMap(position) ? occupied_grid_[address(positionToIndex(position))] != 0 : -1;
}

int LocalGridMap::getInflateOccupancy(const Eigen::Vector3d &position) const
{
  return isInMap(position) ? inflation_counts_[address(positionToIndex(position))] != 0 : -1;
}

void LocalGridMap::setSoftCost(const Eigen::Vector3d &position, double cost)
{
  if (!isInMap(position) || !std::isfinite(cost))
    return;

  auto &stored = soft_costs_[address(positionToIndex(position))];
  stored = std::max(stored, std::clamp(cost, 0.0, 1.0));
}

double LocalGridMap::getSoftCost(const Eigen::Vector3d &position) const
{
  return isInMap(position) ? soft_costs_[address(positionToIndex(position))] : 0.0;
}

bool LocalGridMap::sampleSoftCostBilinear(const Eigen::Vector2d &xy, double &cost,
                                        Eigen::Vector2d &grad) const
{
  cost = 0.0;
  grad.setZero();
  const Eigen::Vector3d ground(xy.x(), xy.y(), 0.0);
  if (!isInMap(ground))
    return false;

  const Eigen::Vector2d first_center = indexToPosition(Eigen::Vector3i::Zero()).head<2>();
  const Eigen::Vector2d last_center = indexToPosition(dimensions_ - Eigen::Vector3i::Ones()).head<2>();
  if ((xy.array() < first_center.array()).any() || (xy.array() > last_center.array()).any())
    return false;

  const Eigen::Vector3i cell = positionToIndex(ground);
  const Eigen::Vector3d center = indexToPosition(cell);
  Eigen::Vector3i lower = cell;
  Eigen::Vector3i upper = cell;
  Eigen::Vector2d fraction = Eigen::Vector2d::Zero();
  Eigen::Vector2d spacing = Eigen::Vector2d::Ones();
  for (int axis = 0; axis < 2; ++axis)
  {
    if (dimensions_[axis] == 1)
      continue;

    lower[axis] = std::clamp(cell[axis] - (xy[axis] < center[axis]), 0, dimensions_[axis] - 2);
    upper[axis] = lower[axis] + 1;
  }
  const Eigen::Vector3d lower_center = indexToPosition(lower);
  const Eigen::Vector3d upper_center = indexToPosition(upper);
  for (int axis = 0; axis < 2; ++axis)
  {
    if (upper_center[axis] > lower_center[axis])
    {
      spacing[axis] = upper_center[axis] - lower_center[axis];
      fraction[axis] = (xy[axis] - lower_center[axis]) / spacing[axis];
    }
  }

  const double c00 = soft_costs_[address(lower)];
  const double c10 = soft_costs_[address({upper.x(), lower.y(), cell.z()})];
  const double c01 = soft_costs_[address({lower.x(), upper.y(), cell.z()})];
  const double c11 = soft_costs_[address(upper)];
  const double bottom = c00 + fraction.x() * (c10 - c00);
  const double top = c01 + fraction.x() * (c11 - c01);
  cost = bottom + fraction.y() * (top - bottom);
  grad.x() = ((1.0 - fraction.y()) * (c10 - c00) + fraction.y() * (c11 - c01)) / spacing.x();
  grad.y() = (top - bottom) / spacing.y();
  return true;
}

void LocalGridMap::setOccupied(const Eigen::Vector3i &index, bool occupied)
{
  const auto cell = address(index);
  const bool changed = occupied ? occupied_.insert(cell).second : occupied_.erase(cell) != 0;
  if (!changed)
    return;
  occupied_grid_[cell] = occupied;

  for (const auto &offset : inflation_offsets_)
  {
    // Check the offset before adding so indices remain representable.
    if ((offset.array() < -index.array()).any() ||
        (offset.array() >= (dimensions_ - index).array()).any())
      continue;
    auto &count = inflation_counts_[address(index + offset)];
    if (occupied)
      ++count;
    else
      --count;
  }
}

void LocalGridMap::insertPointCloud(const std::vector<Eigen::Vector3d> &points,
                                   std::optional<Eigen::Vector3d> sensor_origin)
{
  if (sensor_origin && !isInMap(*sensor_origin))
    return;

  // Clamp grid coordinates at the upper bound to account for rounding.
  const Eigen::Vector3d grid_max = dimensions_.cast<double>().unaryExpr(
      [](double bound) { return std::nextafter(bound, 0.0); });
  const auto to_grid = [&](const Eigen::Vector3d &point) -> Eigen::Vector3d {
    return ((point - parameters_.min_bound) / getResolution()).cwiseMin(grid_max);
  };
  const Eigen::Vector3d ray_start = sensor_origin ? to_grid(*sensor_origin) : Eigen::Vector3d::Zero();
  std::unordered_set<std::size_t> hits, misses;
  RayCaster ray;
  for (const auto &point : points)
  {
    if (!isInMap(point))
      continue;
    hits.insert(address(positionToIndex(point)));
    if (!sensor_origin)
      continue;

    ray.setInput(ray_start, to_grid(point));
    Eigen::Vector3i voxel;
    while (ray.step(voxel))
    {
      const auto cell = address(voxel);
      if (occupied_grid_[cell] != 0)
        misses.insert(cell);
    }
  }

  for (const auto cell : misses)
    if (!hits.count(cell))
      setOccupied(indexFromAddress(cell), false);
  for (const auto cell : hits)
    setOccupied(indexFromAddress(cell), true);
}

void LocalGridMap::reset()
{
  occupied_.clear();
  std::fill(occupied_grid_.begin(), occupied_grid_.end(), 0);
  std::fill(inflation_counts_.begin(), inflation_counts_.end(), 0);
  std::fill(soft_costs_.begin(), soft_costs_.end(), 0.0);
}

double LocalGridMap::getSignedDistance(const Eigen::Vector3d &position) const
{
  const int occupancy = getOccupancy(position);
  if (occupancy < 0)
    return std::numeric_limits<double>::quiet_NaN();

  auto squared_distance = [&](std::size_t cell) {
    const Eigen::Vector3d lower = parameters_.min_bound + indexFromAddress(cell).cast<double>() * getResolution();
    const Eigen::Vector3d upper = (lower.array() + getResolution()).matrix().cwiseMin(parameters_.max_bound);
    return (lower - position).cwiseMax(position - upper).cwiseMax(0.0).squaredNorm();
  };

  double best = std::numeric_limits<double>::infinity();
  if (occupancy == 0)
  {
    for (const auto cell : occupied_)
      best = std::min(best, squared_distance(cell));
    return std::sqrt(best);
  }

  for (std::size_t cell = 0; cell < occupied_grid_.size(); ++cell)
    if (occupied_grid_[cell] == 0)
      best = std::min(best, squared_distance(cell));
  return -std::sqrt(best);
}

bool LocalGridMap::isBoxFree(const Eigen::Vector3d &lower, const Eigen::Vector3d &upper) const
{
  if (!isInMap(lower) || !isInMap(upper) || (lower.array() > upper.array()).any())
    return false;

  if (occupied_.empty())
    return true;

  const Eigen::Vector3i first = positionToIndex(lower);
  const Eigen::Vector3i last = positionToIndex(upper);
  for (int x = first.x(); x <= last.x(); ++x)
    for (int y = first.y(); y <= last.y(); ++y)
      for (int z = first.z(); z <= last.z(); ++z)
        if (inflation_counts_[address({x, y, z})] != 0)
          return false;
  return true;
}

bool LocalGridMap::isSegmentFree(const Eigen::Vector3d &start, const Eigen::Vector3d &end) const
{
  return getInflateOccupancy(start) == 0 && getInflateOccupancy(end) == 0 &&
         isSegmentFree(start, end, 0);
}

bool LocalGridMap::isSegmentFree(const Eigen::Vector3d &start, const Eigen::Vector3d &end, int depth) const
{
  if (isBoxFree(start.cwiseMin(end), start.cwiseMax(end)))
    return true;
  const Eigen::Vector3d middle = start + (end - start) * 0.5;
  return depth < 24 && getInflateOccupancy(middle) == 0 &&
      isSegmentFree(start, middle, depth + 1) && isSegmentFree(middle, end, depth + 1);
}

bool LocalGridMap::isFootprintFree(const Eigen::Vector2d &center, double yaw,
                                  double length, double width) const
{
  bool valid;
  const auto hit = findFootprintObstacle(center, yaw, length, width, valid);
  return valid && !hit.has_value();
}

std::optional<FootprintHit> LocalGridMap::findFootprintObstacle(
    const Eigen::Vector2d &center, double yaw, double length, double width) const
{
  bool valid;
  return findFootprintObstacle(center, yaw, length, width, valid);
}

std::optional<FootprintHit> LocalGridMap::findFootprintObstacle(
    const Eigen::Vector2d &center, double yaw, double length, double width, bool &valid) const
{
  valid = false;
  if (!center.allFinite() || !std::isfinite(yaw) ||
      !std::isfinite(length) || length <= 0 || !std::isfinite(width) || width <= 0)
    return std::nullopt;

  const Eigen::Vector2d u(std::cos(yaw), std::sin(yaw));
  const Eigen::Vector2d v(-u.y(), u.x());
  const Eigen::Vector2d extent = (length / 2) * u.cwiseAbs() + (width / 2) * v.cwiseAbs();
  const Eigen::Vector2d lower = center - extent;
  const Eigen::Vector2d upper = center + extent;
  const Eigen::Vector3d lower_ground(lower.x(), lower.y(), 0.0);
  const Eigen::Vector3d upper_ground(upper.x(), upper.y(), 0.0);
  if (!isInMap(lower_ground) || !isInMap(upper_ground))
    return std::nullopt;
  valid = true;
  if (occupied_.empty())
    return std::nullopt;

  const double resolution = getResolution();
  const Eigen::Vector3i first = positionToIndex(lower_ground);
  const Eigen::Vector3i last = positionToIndex(upper_ground);
  const Eigen::Vector2d voxel_half = Eigen::Vector2d::Constant(resolution / 2);
  const Eigen::Vector2d map_axis_limit = extent + voxel_half;
  const double u_limit = length / 2 + voxel_half.dot(u.cwiseAbs());
  const double v_limit = width / 2 + voxel_half.dot(v.cwiseAbs());
  std::optional<FootprintHit> hit;
  // Include neighbors at grid boundaries so touching a voxel counts as collision.
  for (int x = std::max(0, first.x() - 1); x <= std::min(last.x() + 1, dimensions_.x() - 1); ++x)
    for (int y = std::max(0, first.y() - 1); y <= std::min(last.y() + 1, dimensions_.y() - 1); ++y)
    {
      const Eigen::Vector3i index(x, y, first.z());
      if (occupied_grid_[address(index)] == 0)
        continue;

      const Eigen::Vector2d voxel_lower =
          parameters_.min_bound.head<2>() + resolution * Eigen::Vector2d(x, y);
      const Eigen::Vector2d delta = voxel_lower + voxel_half - center;
      const double u_projection = std::abs(delta.dot(u));
      const double v_projection = std::abs(delta.dot(v));
      if ((delta.cwiseAbs().array() <= map_axis_limit.array()).all() &&
          u_projection <= u_limit && v_projection <= v_limit)
      {
        const double clearance = std::max({(delta.cwiseAbs() - map_axis_limit).maxCoeff(),
                                           u_projection - u_limit, v_projection - v_limit});
        if (!hit || clearance < hit->clearance)
          hit = FootprintHit{indexToPosition(index).head<2>(), clearance};
      }
    }
  return hit;
}

} // namespace elastic_local_planner
