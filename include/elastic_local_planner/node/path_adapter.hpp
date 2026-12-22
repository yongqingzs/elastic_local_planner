// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Geometry>
#include <geometry_msgs/msg/pose.hpp>
#include <nav_msgs/msg/path.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/header.hpp>

#include "elastic_local_planner/bspline_opt/uniform_bspline.h"

namespace elastic_local_planner
{

bool sameGlobalFrame(const std::string &frame, const std::string &world_frame);
std::optional<Eigen::Isometry3d> worldFromBody(const geometry_msgs::msg::Pose &pose);
// Same origin as the body, with roll and pitch removed for ground planning.
Eigen::Isometry3d worldFromLevelBody(const Eigen::Isometry3d &world_from_body);

struct TerrainPoint
{
  Eigen::Vector3d position;
  double intensity;
};

struct TerrainFilter
{
  double radius{5.0};
  double min_height{-1.0};
  double max_height{1.0};
  // Traversability threshold. Height is represented by position.z().
  double obstacle_height_thresh{0.2};
  double cost_traversity_thresh{1.0};
  int min_obstacle_neighbors{1};
  double neighbor_radius{0.18};
};

std::optional<std::vector<TerrainPoint>> readTerrain(const sensor_msgs::msg::PointCloud2 &cloud);
std::vector<TerrainPoint> cropObstacles(const std::vector<TerrainPoint> &points,
                                       const Eigen::Isometry3d &planning_from_cloud,
                                       const TerrainFilter &filter);

std::vector<TerrainPoint> cropSoftCostPoints(const std::vector<TerrainPoint> &points,
                                            const Eigen::Isometry3d &planning_from_cloud,
                                            const TerrainFilter &filter);

struct LocalTarget
{
  Eigen::Vector3d position;
  double closest_arc;
  bool reached;
  bool final_approach;
};

class ReferencePath
{
public:
  // Empty or invalid paths clear the reference. Repeated geometry preserves progress.
  bool update(const nav_msgs::msg::Path &path, const std::string &world_frame);
  std::optional<LocalTarget> select(const Eigen::Vector3d &position, double horizon,
                                    double goal_tolerance, double max_vertical_distance = 1.2);
  double distanceTo(const Eigen::Vector3d &position) const;
  std::vector<Eigen::Vector3d> corridor(double horizon) const;

private:
  std::vector<Eigen::Vector3d> points_;
  std::vector<double> arcs_;
  double progress_{0.0};
};

nav_msgs::msg::Path sampleBodyPath(const UniformBspline &spline,
                                  const Eigen::Isometry3d &body_from_spline,
                                  const std_msgs::msg::Header &header, double spacing);

// Inputs are in the level body frame, with the robot at the origin.
double reasonableGoalPathLength(const Eigen::Vector3d &goal);
bool isReasonableGoalPath(const nav_msgs::msg::Path &path, const Eigen::Vector3d &goal);

}  // namespace elastic_local_planner
