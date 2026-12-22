// SPDX-License-Identifier: Apache-2.0
// Adapted for standalone use from the upstream ROS 1 planner.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_set>
#include <vector>

#include <Eigen/Core>

namespace elastic_local_planner
{

struct GridMapParameters
{
  Eigen::Vector3d min_bound{-10.0, -10.0, -2.0};
  Eigen::Vector3d max_bound{10.0, 10.0, 4.0};
  double resolution{0.1};
  double robot_radius{0.25};
  // Robot extent relative to the planned position, including it in [min, max].
  double robot_min_height{-0.15};
  double robot_max_height{0.35};
};

struct FootprintHit
{
  Eigen::Vector2d obstacle_point;
  double clearance;
};

class LocalGridMap
{
public:
  using Ptr = std::shared_ptr<LocalGridMap>;

  explicit LocalGridMap(const GridMapParameters &parameters = {});

  // Without an origin, add occupied endpoints. With an origin, clear cells
  // traversed by rays before adding all endpoints. Hits take priority in a cloud.
  // Points outside the map and non-finite points are ignored.
  void insertPointCloud(const std::vector<Eigen::Vector3d> &points,
                        std::optional<Eigen::Vector3d> sensor_origin = std::nullopt);

  // Accepts XYZ ranges, including pcl::PointCloud<pcl::PointXYZ> and vectors
  // of pcl::PointXYZ with either standard or aligned allocators.
  template<class PointRange>
  void insertPointCloud(const PointRange &points,
                        std::optional<Eigen::Vector3d> sensor_origin = std::nullopt)
  {
    std::vector<Eigen::Vector3d> positions;
    positions.reserve(points.size());
    for (const auto &point : points)
      positions.push_back(pointPosition(point));
    insertPointCloud(positions, sensor_origin);
  }

  void reset();
  double getResolution() const { return parameters_.resolution; }
  bool isInMap(const Eigen::Vector3d &position) const;

  // Return -1 outside the map, 0 for free and 1 for occupied.
  int getOccupancy(const Eigen::Vector3d &position) const;
  int getInflateOccupancy(const Eigen::Vector3d &position) const;

  void setSoftCost(const Eigen::Vector3d &position, double cost);
  double getSoftCost(const Eigen::Vector3d &position) const;
  bool sampleSoftCostBilinear(const Eigen::Vector2d &xy, double &cost, Eigen::Vector2d &grad) const;

  // Signed Euclidean distance to raw occupancy, represented by voxel boxes.
  // Positive in free space, negative inside occupied space, NaN outside the map.
  double getSignedDistance(const Eigen::Vector3d &position) const;

  // The caller checks isInMap before converting a world position to an index.
  Eigen::Vector3i positionToIndex(const Eigen::Vector3d &position) const;
  Eigen::Vector3d indexToPosition(const Eigen::Vector3i &index) const;
  bool isIndexInMap(const Eigen::Vector3i &index) const;
  bool isBoxFree(const Eigen::Vector3d &lower, const Eigen::Vector3d &upper) const;
  bool isSegmentFree(const Eigen::Vector3d &start, const Eigen::Vector3d &end) const;
  // Check an oriented rectangle against raw occupancy in the layer containing z = 0.
  bool isFootprintFree(const Eigen::Vector2d &center, double yaw, double length, double width) const;
  // Return the deepest overlap, or an empty result for a clear or invalid footprint.
  std::optional<FootprintHit> findFootprintObstacle(const Eigen::Vector2d &center, double yaw,
                                                   double length, double width) const;

private:
  static Eigen::Vector3d pointPosition(const Eigen::Vector3d &point) { return point; }

  template<class Point>
  static Eigen::Vector3d pointPosition(const Point &point)
  {
    return {point.x, point.y, point.z};
  }

  std::size_t address(const Eigen::Vector3i &index) const;
  Eigen::Vector3i indexFromAddress(std::size_t cell) const;
  void setOccupied(const Eigen::Vector3i &index, bool occupied);
  bool isSegmentFree(const Eigen::Vector3d &start, const Eigen::Vector3d &end, int depth) const;
  std::optional<FootprintHit> findFootprintObstacle(const Eigen::Vector2d &center, double yaw,
                                                   double length, double width, bool &valid) const;

  GridMapParameters parameters_;
  Eigen::Vector3i dimensions_;
  std::vector<Eigen::Vector3i> inflation_offsets_;
  std::vector<std::size_t> inflation_counts_;
  std::vector<std::uint8_t> occupied_grid_;
  std::vector<double> soft_costs_;
  std::unordered_set<std::size_t> occupied_;
};

} // namespace elastic_local_planner
