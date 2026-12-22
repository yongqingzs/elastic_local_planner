// SPDX-License-Identifier: Apache-2.0
#include "elastic_local_planner/node/path_adapter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <string_view>
#include <unordered_map>

#include "elastic_local_planner/node/xy_cell.hpp"

namespace elastic_local_planner
{
namespace
{
using Vec3 = Eigen::Vector3d;
using Cloud = sensor_msgs::msg::PointCloud2;
using Field = sensor_msgs::msg::PointField;

Vec3 positionOf(const geometry_msgs::msg::Point &point)
{
  return {point.x, point.y, point.z};
}

double readFloat(const uint8_t *source, unsigned size, bool swap_bytes)
{
  std::array<uint8_t, sizeof(double)> bytes{};
  std::copy_n(source, size, bytes.begin());
  if (swap_bytes)
    std::reverse(bytes.begin(), bytes.begin() + size);
  if (size == sizeof(float))
  {
    float value;
    std::memcpy(&value, bytes.data(), sizeof(value));
    return value;
  }
  double value;
  std::memcpy(&value, bytes.data(), sizeof(value));
  return value;
}
}  // namespace

bool sameGlobalFrame(const std::string &frame, const std::string &world_frame)
{
  // This navigation stack uses identity-aligned map, odom, and world frames.
  const auto is_global = [](std::string_view id) {
    return id == "map" || id == "odom" || id == "world";
  };
  return frame.empty() || frame == world_frame || (is_global(frame) && is_global(world_frame));
}

std::optional<Eigen::Isometry3d> worldFromBody(const geometry_msgs::msg::Pose &pose)
{
  const auto &q = pose.orientation;
  Eigen::Quaterniond rotation(q.w, q.x, q.y, q.z);
  const Vec3 position = positionOf(pose.position);
  const double norm = rotation.coeffs().stableNorm();
  if (!position.allFinite() || !std::isfinite(norm) || norm < 1e-12)
    return std::nullopt;
  rotation.coeffs() /= norm;
  Eigen::Isometry3d result = Eigen::Isometry3d::Identity();
  result.linear() = rotation.toRotationMatrix();
  result.translation() = position;
  return result;
}

Eigen::Isometry3d worldFromLevelBody(const Eigen::Isometry3d &world_from_body)
{
  const auto &rotation = world_from_body.linear();
  const double yaw = std::atan2(rotation(1, 0), rotation(0, 0));
  Eigen::Isometry3d result = Eigen::Isometry3d::Identity();
  result.linear() = Eigen::AngleAxisd(yaw, Vec3::UnitZ()).toRotationMatrix();
  result.translation() = world_from_body.translation();
  return result;
}

std::optional<std::vector<TerrainPoint>> readTerrain(const Cloud &cloud)
{
  // Honor organized clouds, row padding, arbitrary field order and byte order.
  const std::array<std::string_view, 4> names{"x", "y", "z", "intensity"};
  std::array<const Field *, names.size()> fields{};
  std::array<unsigned, names.size()> sizes{};
  for (std::size_t i = 0; i < fields.size(); ++i)
  {
    const auto field = std::find_if(cloud.fields.begin(), cloud.fields.end(),
        [&](const Field &item) { return item.name == names[i]; });
    if (field == cloud.fields.end() || field->count != 1 ||
        (field->datatype != Field::FLOAT32 && field->datatype != Field::FLOAT64))
      return std::nullopt;
    sizes[i] = field->datatype == Field::FLOAT32 ? sizeof(float) : sizeof(double);
    if (static_cast<std::uint64_t>(field->offset) + sizes[i] > cloud.point_step)
      return std::nullopt;
    fields[i] = &*field;
  }
  if (cloud.height == 0 ||
      static_cast<std::uint64_t>(cloud.width) * cloud.point_step > cloud.row_step ||
      static_cast<std::uint64_t>(cloud.height) * cloud.row_step > cloud.data.size())
    return std::nullopt;

  std::vector<TerrainPoint> points;
  if (cloud.width == 0)
    return points;
  points.reserve(static_cast<std::size_t>(cloud.width) * cloud.height);
  const uint16_t endian_probe = 1;
  const bool host_bigendian = *reinterpret_cast<const unsigned char *>(&endian_probe) == 0;
  const bool swap_bytes = cloud.is_bigendian != host_bigendian;
  for (std::size_t row = 0; row < cloud.height; ++row)
  {
    const auto *record = cloud.data.data() + row * cloud.row_step;
    for (std::size_t column = 0; column < cloud.width; ++column, record += cloud.point_step)
    {
      std::array<double, names.size()> values;
      for (std::size_t i = 0; i < fields.size(); ++i)
        values[i] = readFloat(record + fields[i]->offset, sizes[i], swap_bytes);
      const Vec3 position(values[0], values[1], values[2]);
      if (position.allFinite() && std::isfinite(values[3]))
        points.push_back({position, values[3]});
    }
  }
  if (points.empty())
    return std::nullopt;
  return points;
}

std::vector<TerrainPoint> cropObstacles(const std::vector<TerrainPoint> &points,
                                       const Eigen::Isometry3d &planning_from_cloud,
                                       const TerrainFilter &filter)
{
  std::vector<TerrainPoint> result;
  const double radius_squared = filter.radius * filter.radius;
  for (const auto &point : points)
  {
    if (!point.position.allFinite() || !std::isfinite(point.intensity) ||
        point.intensity >= filter.obstacle_height_thresh)
      continue;
    const Vec3 local = planning_from_cloud * point.position;
    if (local.z() > filter.min_height && local.z() < filter.max_height &&
        local.head<2>().squaredNorm() < radius_squared)
      result.push_back({local, point.intensity});
  }
  if (filter.min_obstacle_neighbors <= 0 || !(filter.neighbor_radius > 0.0) ||
      !std::isfinite(filter.neighbor_radius))
    return result;

  using Quadrants = std::array<std::vector<std::size_t>, 4>;
  std::unordered_map<XYCell, Quadrants, XYCellHash> cells;
  cells.reserve(result.size());
  const double radius = filter.neighbor_radius;
  const auto minimum = static_cast<std::size_t>(filter.min_obstacle_neighbors);
  const auto cellOf = [&](const TerrainPoint &point) {
    return xyCell(point.position.x(), point.position.y(), radius);
  };
  const auto quadrantOf = [&](const TerrainPoint &point, const XYCell &cell) {
    const bool right = point.position.x() / radius - cell.first >= 0.5;
    const bool top = point.position.y() / radius - cell.second >= 0.5;
    return 2 * right + top;
  };
  for (std::size_t i = 0; i < result.size(); ++i)
  {
    const auto cell = cellOf(result[i]);
    cells[cell][quadrantOf(result[i], cell)].push_back(i);
  }

  std::vector<TerrainPoint> clustered;
  clustered.reserve(result.size());
  for (std::size_t i = 0; i < result.size(); ++i)
  {
    const auto key = cellOf(result[i]);
    const auto [x, y] = key;
    const auto &own_quadrant = cells.at(key)[quadrantOf(result[i], key)];
    // A quadrant's diagonal is shorter than the radius. Only quadrants with at
    // most the requested neighbor count need pairwise distance checks.
    std::size_t neighbors = own_quadrant.size() - 1;
    for (int dx = -1; dx <= 1 && neighbors < minimum; ++dx)
      for (int dy = -1; dy <= 1 && neighbors < minimum; ++dy)
      {
        const auto cell = cells.find({x + dx, y + dy});
        if (cell == cells.end())
          continue;
        for (const auto &quadrant : cell->second)
        {
          if (&quadrant == &own_quadrant)
            continue;
          for (const auto other : quadrant)
            if ((result[other].position - result[i].position).head<2>().squaredNorm() <=
                radius * radius && ++neighbors == minimum)
              break;
          if (neighbors >= minimum)
            break;
        }
      }
    if (neighbors >= minimum)
      clustered.push_back(result[i]);
  }
  return clustered;
}

std::vector<TerrainPoint> cropSoftCostPoints(const std::vector<TerrainPoint> &points,
                                            const Eigen::Isometry3d &planning_from_cloud,
                                            const TerrainFilter &filter)
{
  std::vector<TerrainPoint> result;
  for (const auto &point : points)
  {
    if (!point.position.allFinite() || !std::isfinite(point.intensity) ||
        !(point.intensity >= filter.obstacle_height_thresh &&
          point.intensity < filter.cost_traversity_thresh))
      continue;

    const Vec3 local = planning_from_cloud * point.position;
    if (local.z() > filter.min_height && local.z() < filter.max_height &&
        local.head<2>().stableNorm() < filter.radius)
      result.push_back({local, point.intensity});
  }
  return result;
}

bool ReferencePath::update(const nav_msgs::msg::Path &path, const std::string &world_frame)
{
  std::vector<Vec3> points;
  std::vector<double> arcs;
  bool valid = sameGlobalFrame(path.header.frame_id, world_frame);
  if (valid)
  {
    points.reserve(path.poses.size());
    arcs.reserve(path.poses.size());
    for (const auto &pose : path.poses)
    {
      const Vec3 position = positionOf(pose.pose.position);
      if (!position.allFinite() || !sameGlobalFrame(pose.header.frame_id, world_frame))
      {
        valid = false;
        break;
      }
      const double arc = points.empty() ? 0.0 :
          arcs.back() + (position - points.back()).head<2>().stableNorm();
      if (!std::isfinite(arc))
      {
        valid = false;
        break;
      }
      if (!arcs.empty() && arc == arcs.back())
        points.back() = position;
      else
      {
        points.push_back(position);
        arcs.push_back(arc);
      }
    }
  }
  if (!valid)
  {
    points.clear();
    arcs.clear();
  }
  if (points != points_)
  {
    points_ = std::move(points);
    arcs_ = std::move(arcs);
    progress_ = 0.0;
  }
  return valid && !points_.empty();
}

std::optional<LocalTarget> ReferencePath::select(const Vec3 &position, double horizon,
                                                double goal_tolerance, double max_vertical_distance)
{
  if (points_.empty() || !position.allFinite() || !std::isfinite(horizon) || horizon <= 0 ||
      !std::isfinite(goal_tolerance) || goal_tolerance < 0 ||
      !std::isfinite(max_vertical_distance) || max_vertical_distance < 0)
    return std::nullopt;
  double closest_arc = progress_;
  double best_distance = std::numeric_limits<double>::infinity();
  const auto first = std::upper_bound(arcs_.begin(), arcs_.end(), progress_);
  const auto projectUntil = [&](double end_arc) {
    for (std::size_t i = first - arcs_.begin(); i < points_.size() && arcs_[i - 1] <= end_arc; ++i)
    {
      const Vec3 delta = points_[i] - points_[i - 1];
      const double length = arcs_[i] - arcs_[i - 1];
      const double offset = std::clamp((position - points_[i - 1]).head<2>().dot(
          delta.head<2>() / length), std::max(0.0, progress_ - arcs_[i - 1]),
          std::min(length, end_arc - arcs_[i - 1]));
      const Vec3 projected = points_[i - 1] + (offset / length) * delta;
      if (std::abs(projected.z() - position.z()) > max_vertical_distance)
        continue;
      const double distance = (position - projected).head<2>().squaredNorm();
      if (distance < best_distance)
      {
        best_distance = distance;
        closest_arc = arcs_[i - 1] + offset;
      }
    }
  };
  const double window_end = progress_ + std::max(horizon, 4.0);
  projectUntil(std::min(window_end, arcs_.back()));
  if (!std::isfinite(best_distance) && window_end < arcs_.back())
    projectUntil(arcs_.back());

  progress_ = closest_arc;
  const bool terminal_height_matches = std::abs(points_.back().z() - position.z()) <= max_vertical_distance;
  if (terminal_height_matches && arcs_.back() - progress_ <= goal_tolerance &&
      (points_.back() - position).head<2>().norm() <= goal_tolerance)
    return LocalTarget{points_.back(), progress_, true, true};

  const double target_arc = progress_ + horizon;
  const auto end = std::upper_bound(arcs_.begin(), arcs_.end(), target_arc);
  if (end == arcs_.end())
    return LocalTarget{points_.back(), progress_, false, terminal_height_matches};
  const std::size_t i = end - arcs_.begin();
  const double fraction = (target_arc - arcs_[i - 1]) / (arcs_[i] - arcs_[i - 1]);
  return LocalTarget{points_[i - 1] + fraction * (points_[i] - points_[i - 1]), progress_, false, false};
}

double ReferencePath::distanceTo(const Vec3 &position) const
{
  if (points_.empty())
    return std::numeric_limits<double>::infinity();
  double distance = (position - points_.front()).head<2>().norm();
  for (std::size_t i = 1; i < points_.size(); ++i)
  {
    const auto offset = (position - points_[i - 1]).head<2>();
    const Eigen::Vector2d direction = (points_[i] - points_[i - 1]).head<2>() /
                           (arcs_[i] - arcs_[i - 1]);
    const double projection = std::clamp(offset.dot(direction), 0.0, arcs_[i] - arcs_[i - 1]);
    distance = std::min(distance, (offset - projection * direction).norm());
  }
  return distance;
}

std::vector<Vec3> ReferencePath::corridor(double horizon) const
{
  std::vector<Vec3> result;
  if (points_.empty())
    return result;
  const double end = std::min(progress_ + horizon, arcs_.back());
  const auto at = [&](double arc) -> Vec3 {
    const auto after = std::upper_bound(arcs_.begin(), arcs_.end(), arc);
    if (after == arcs_.end())
      return points_.back();
    const auto i = after - arcs_.begin();
    const double fraction = (arc - arcs_[i - 1]) / (arcs_[i] - arcs_[i - 1]);
    return points_[i - 1] + fraction * (points_[i] - points_[i - 1]);
  };
  result.push_back(at(progress_));
  for (auto it = std::upper_bound(arcs_.begin(), arcs_.end(), progress_);
       it != arcs_.end() && *it < end; ++it)
    result.push_back(points_[it - arcs_.begin()]);
  if (end > progress_)
    result.push_back(at(end));
  return result;
}

nav_msgs::msg::Path sampleBodyPath(const UniformBspline &spline,
                                  const Eigen::Isometry3d &body_from_spline,
                                  const std_msgs::msg::Header &header, double spacing)
{
  nav_msgs::msg::Path path;
  path.header = header;
  const double duration = spline.getTimeSum();
  const auto control_points = spline.getControlPoint();
  if (!std::isfinite(spacing) || spacing <= 0 || !std::isfinite(duration) || duration <= 0 ||
      control_points.rows() != 3 || control_points.cols() < 2 || !control_points.allFinite() ||
      spline.getKnot().size() <= control_points.cols() + 1)
    return path;

  const auto velocity = spline.getDerivative();
  const auto velocity_points = velocity.getControlPoint();
  if (!velocity_points.allFinite())
    return path;
  const double max_speed = velocity_points.colwise().norm().maxCoeff();
  const double dense_count = std::ceil(8 * duration * max_speed / spacing);
  if (!std::isfinite(dense_count) || dense_count > 100000)
    return path;
  const auto dense_segments = static_cast<std::size_t>(std::max(1.0, dense_count));
  const double dt = duration / dense_segments;
  std::vector<double> arc(dense_segments + 1, 0.0);
  Vec3 previous = spline.evaluateDeBoorT(0.0);
  for (std::size_t i = 1; i <= dense_segments; ++i)
  {
    const Vec3 current = spline.evaluateDeBoorT(i * dt);
    arc[i] = arc[i - 1] + (current - previous).norm();
    previous = current;
  }
  if (!std::isfinite(arc.back()))
    return path;
  const auto segments = static_cast<std::size_t>(std::ceil(arc.back() / spacing));
  path.poses.reserve(segments + 1);
  std::size_t edge = 1;
  for (std::size_t i = 0; i <= segments; ++i)
  {
    double time = 0.0;
    if (i > 0 && i == segments)
      time = duration;
    else if (i > 0)
    {
      const double distance = arc.back() * i / segments;
      while (edge < dense_segments && arc[edge] <= distance)
        ++edge;
      time = (edge - 1 + (distance - arc[edge - 1]) / (arc[edge] - arc[edge - 1])) * dt;
    }
    const Vec3 point = body_from_spline * Vec3(spline.evaluateDeBoorT(time));
    Vec3 tangent = body_from_spline.linear() * Vec3(velocity.evaluateDeBoorT(time));
    if (tangent.head<2>().squaredNorm() < 1e-16)
    {
      // Stopped endpoints and repeated controls have no analytic heading.
      const Vec3 before = spline.evaluateDeBoorT(std::max(0.0, time - dt));
      const Vec3 after = spline.evaluateDeBoorT(std::min(duration, time + dt));
      tangent = body_from_spline.linear() * (after - before);
    }
    const double yaw = std::atan2(tangent.y(), tangent.x());
    auto &pose = path.poses.emplace_back();
    pose.header = header;
    pose.pose.position.x = point.x();
    pose.pose.position.y = point.y();
    pose.pose.position.z = point.z();
    pose.pose.orientation.z = std::sin(yaw / 2.0);
    pose.pose.orientation.w = std::cos(yaw / 2.0);
  }
  return path;
}

double reasonableGoalPathLength(const Vec3 &goal)
{
  const double distance = goal.head<2>().norm();
  // Keep a fixed detour allowance for short goals and scale it over longer lookaheads.
  return std::max(1.65 * distance, distance + 0.8);
}

bool isReasonableGoalPath(const nav_msgs::msg::Path &path, const Vec3 &goal)
{
  const double distance = goal.head<2>().norm();
  if (path.poses.size() < 2 || !std::isfinite(distance))
    return false;

  const double max_length = reasonableGoalPathLength(goal);
  const bool goal_ahead = goal.x() > 0.3 && std::abs(std::atan2(goal.y(), goal.x())) < 1.2;
  // Leave room for a short setback when steering around a nearby obstacle.
  const double max_setback = std::max(0.35, 0.25 * distance);
  Eigen::Vector2d previous = Eigen::Vector2d::Zero();
  double length = 0.0;
  for (const auto &pose : path.poses)
  {
    const auto &position = pose.pose.position;
    const Eigen::Vector2d point(position.x, position.y);
    if (!point.allFinite() || (goal_ahead && point.x() < -max_setback))
      return false;
    length += (point - previous).norm();
    if (length > max_length)
      return false;
    previous = point;
  }
  return true;
}

}  // namespace elastic_local_planner
