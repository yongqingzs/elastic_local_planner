// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "elastic_local_planner/plan_manage/planner_manager.hpp"

namespace elastic_local_planner
{
namespace
{

using Vec3 = Eigen::Vector3d;

class CorePlanning : public ::testing::Test
{
protected:
  CorePlanning()
  {
    GridMapParameters parameters;
    parameters.min_bound = {-4.0, -3.0, -1.0};
    parameters.max_bound = {4.0, 3.0, 2.0};
    parameters.robot_radius = 0.3;
    parameters.robot_min_height = -0.15;
    parameters.robot_max_height = 0.4;
    map = std::make_shared<LocalGridMap>(parameters);
  }

  void expectFreePath(const std::vector<Vec3> &path)
  {
    ASSERT_GT(path.size(), 2u);
    EXPECT_TRUE(path.front().isApprox(start, 1e-9));
    EXPECT_TRUE(path.back().isApprox(goal, 1e-9));
    for (const auto &point : path)
    {
      ASSERT_TRUE(point.allFinite());
      ASSERT_EQ(map->getInflateOccupancy(point), 0) << point.transpose();
    }
  }

  const Vec3 start{-2.05, 0.05, 0.35};
  const Vec3 goal{2.05, 0.05, 0.35};
  const Vec3 obstacle{0.05, 0.05, 0.35};
  std::shared_ptr<LocalGridMap> map;
};

TEST_F(CorePlanning, EmptyMapPlansSmoothTrajectoryToGoal)
{
  PlannerManager planner(map);
  EXPECT_TRUE(planner.sampleLocalPath(0.02).empty());
  ASSERT_TRUE(planner.planGlobalTraj(start, goal));
  const auto &global = planner.globalTrajectory();
  ASSERT_GT(global.duration, 0.0);
  EXPECT_TRUE(global.position.evaluate(0.0).isApprox(start, 1e-9));
  EXPECT_TRUE(global.position.evaluate(global.duration).isApprox(goal, 1e-9));

  ASSERT_TRUE(planner.reboundReplan(start, goal));
  expectFreePath(planner.sampleLocalPath(0.013));
  const auto &local = planner.localTrajectory();
  EXPECT_TRUE(local.velocity.evaluateDeBoorT(0).isZero(1e-9));
  EXPECT_TRUE(local.velocity.evaluateDeBoorT(local.duration).isZero(1e-9));

  const double interval = local.position.getInterval();
  for (double knot = interval; knot < local.duration - interval / 2; knot += interval)
  {
    EXPECT_TRUE(local.velocity.evaluateDeBoorT(knot - 1e-7).isApprox(
        local.velocity.evaluateDeBoorT(knot + 1e-7), 1e-5));
    EXPECT_LT((local.acceleration.evaluateDeBoorT(knot - 1e-7) -
               local.acceleration.evaluateDeBoorT(knot + 1e-7)).norm(), 1e-5);
  }
}

TEST_F(CorePlanning, SingleObstacleInflatesAndBothPlannersDetour)
{
  map->insertPointCloud({obstacle});
  ASSERT_EQ(map->getOccupancy(obstacle), 1);
  const Vec3 inflated = obstacle + Vec3(0.2, 0.0, -0.2);
  ASSERT_EQ(map->getOccupancy(inflated), 0);
  ASSERT_EQ(map->getInflateOccupancy(inflated), 1);
  EXPECT_EQ(map->getInflateOccupancy(obstacle + Vec3(0.3, 0.2, 0.0)), 1);
  EXPECT_EQ(map->getInflateOccupancy(obstacle + Vec3(0.0, 0.0, 0.4)), 0);
  EXPECT_FALSE(map->isSegmentFree(start, goal));

  DynAStar search(map);
  ASSERT_EQ(search.search(start, goal), AStarResult::Success);
  expectFreePath(search.getPath());
  for (std::size_t i = 1; i < search.getPath().size(); ++i)
    EXPECT_TRUE(map->isSegmentFree(search.getPath()[i - 1], search.getPath()[i]));

  PlannerManager planner(map);
  ASSERT_TRUE(planner.planGlobalTraj(start, goal));
  ASSERT_TRUE(planner.reboundReplan(start, goal));
  const auto samples = planner.sampleLocalPath(0.005);
  expectFreePath(samples);
  EXPECT_TRUE(std::any_of(samples.begin(), samples.end(),
      [&](const Vec3 &point) { return std::abs(point.y() - start.y()) > 0.3; }));

  EXPECT_LT(map->getSignedDistance(obstacle), 0);
  EXPECT_GT(map->getSignedDistance(goal), 0);
}

TEST_F(CorePlanning, PathLengthLimitPrunesDetours)
{
  const auto deadline = DynAStar::Deadline::max();
  const double direct_length = (goal - start).norm();
  const double tight_limit = direct_length + 0.01;
  const double detour_limit = direct_length + 1.0;
  DynAStar search(map);
  EXPECT_EQ(search.search(start, goal, false, deadline, direct_length - 0.01), AStarResult::NoPath);
  ASSERT_EQ(search.search(start, goal, false, deadline, direct_length), AStarResult::Success);

  map->insertPointCloud({obstacle});
  ASSERT_FALSE(map->isSegmentFree(start, goal));
  EXPECT_EQ(search.search(start, goal, false, deadline, tight_limit), AStarResult::NoPath);
  EXPECT_TRUE(search.getPath().empty());
  ASSERT_EQ(search.search(start, goal, false, deadline, detour_limit), AStarResult::Success);
  expectFreePath(search.getPath());

  PlannerManager planner(map);
  int candidates = 0;
  const auto check = [&](const UniformBspline &) {
    ++candidates;
    return true;
  };
  EXPECT_FALSE(planner.reboundReplan(start, goal, check, deadline, tight_limit));
  EXPECT_EQ(candidates, 0);
  EXPECT_TRUE(planner.reboundReplan(start, goal, check, deadline, detour_limit));
  EXPECT_GT(candidates, 0);
}

TEST_F(CorePlanning, GridSearchFindsDetourAroundWallWithoutLengthLimit)
{
  std::vector<Vec3> wall;
  for (int i = -12; i <= 12; ++i)
    wall.emplace_back(obstacle.x(), obstacle.y() + i * map->getResolution(), obstacle.z());
  map->insertPointCloud(wall);

  PlannerManager planner(map);
  const auto deadline = DynAStar::Deadline::max();
  const double limit = (goal - start).norm() + 0.5;
  ASSERT_FALSE(map->isSegmentFree(start, goal));
  EXPECT_TRUE(planner.searchGridPath(start, goal, deadline, limit).empty());
  const auto path = planner.searchGridPath(
      start, goal, deadline, std::numeric_limits<double>::infinity());
  ASSERT_NO_FATAL_FAILURE(expectFreePath(path));
  double length = 0.0;
  for (std::size_t i = 1; i < path.size(); ++i)
  {
    EXPECT_TRUE(map->isSegmentFree(path[i - 1], path[i]));
    length += (path[i] - path[i - 1]).norm();
  }
  EXPECT_GT(length, limit);
  EXPECT_TRUE(planner.searchGridPath(start, goal, DynAStar::Deadline::min(),
                                     std::numeric_limits<double>::infinity()).empty());
}

TEST_F(CorePlanning, RejectedSplineFallsBackAndDoesNotReplaceAcceptedTrajectory)
{
  PlannerManager planner(map);
  ASSERT_TRUE(planner.reboundReplan(start, goal));
  const auto initial_id = planner.localTrajectory().id;
  int candidates = 0;
  ASSERT_TRUE(planner.reboundReplan(start, goal, [&](const UniformBspline &) {
    return ++candidates == 2;
  }));
  EXPECT_EQ(candidates, 2);
  EXPECT_EQ(planner.localTrajectory().id, initial_id + 1);

  EXPECT_FALSE(planner.reboundReplan(start, goal, [](const UniformBspline &) { return false; }));
  EXPECT_EQ(planner.localTrajectory().id, initial_id + 1);
  EXPECT_FALSE(planner.reboundReplan(start, goal, {}, DynAStar::Deadline::min()));
  EXPECT_EQ(planner.localTrajectory().id, initial_id + 1);
  expectFreePath(planner.sampleLocalPath(0.02));
}

TEST_F(CorePlanning, TraversabilityCostBendsFreePathAwayFromTerrain)
{
  const Vec3 offset(0.0, 0.05, 0.0);
  const Vec3 from = start + offset;
  const Vec3 to = goal + offset;
  for (int x = -8; x <= 8; ++x)
    map->setSoftCost({(x + 0.5) * map->getResolution(), 0.15, 0.0}, 1.0);

  PlannerManager baseline(map);
  ASSERT_TRUE(baseline.reboundReplan(from, to));
  const auto straight = baseline.sampleLocalPath(0.02);
  ASSERT_GT(straight.size(), 2u);
  for (const auto &point : straight)
    EXPECT_NEAR(point.y(), from.y(), 1e-9);

  PlanParameters parameters;
  parameters.traversability_cost_weight = 0.5;
  PlannerManager planner(map, parameters);
  ASSERT_TRUE(planner.reboundReplan(from, to));
  const auto path = planner.sampleLocalPath(0.02);
  ASSERT_GT(path.size(), 2u);
  EXPECT_TRUE(path.front().isApprox(from, 1e-9));
  EXPECT_TRUE(path.back().isApprox(to, 1e-9));
  EXPECT_TRUE(BsplineOptimizer::isCollisionFree(
      planner.localTrajectory().position.getControlPoint(), *map));
  EXPECT_TRUE(std::any_of(path.begin(), path.end(), [&](const Vec3 &point) {
    return std::abs(point.x()) < 0.5 && point.y() < from.y() - 0.03;
  }));

  const auto &trajectory = planner.localTrajectory();
  for (double t = 0; t <= trajectory.duration; t += 0.02)
  {
    const Vec3 point = trajectory.position.evaluateDeBoorT(t);
    const Vec3 velocity = trajectory.velocity.evaluateDeBoorT(t);
    EXPECT_TRUE(map->isFootprintFree(point.head<2>(), std::atan2(velocity.y(), velocity.x()),
                                     1.0, 0.47));
  }
}

TEST(BsplineFootprintClearance, ReboundPushesPathAwayFromRotatedFootprintCorner)
{
  GridMapParameters grid;
  grid.min_bound = {-2.0025, -2.0025, -0.0025};
  grid.max_bound = {2.0025, 2.0025, 0.0025};
  grid.resolution = 0.005;
  grid.robot_radius = 0.22;
  auto map = std::make_shared<LocalGridMap>(grid);
  // The obstacle clips the rotated footprint corner while leaving the inflated centerline free.
  const Vec3 corner_obstacle(0.18, 0.515, 0.0);
  map->insertPointCloud({corner_obstacle});

  Eigen::MatrixXd seed(3, 13);
  for (int i = 0; i < seed.cols(); ++i)
  {
    const double xy = 0.2 * (i - seed.cols() / 2);
    seed.col(i) = Vec3(xy, xy, 0.0);
  }

  BsplineOptimizer::Parameters parameters;
  BsplineOptimizer baseline(map, parameters);
  EXPECT_TRUE(baseline.initControlPoints(seed).empty());
  Eigen::MatrixXd straight;
  ASSERT_TRUE(baseline.BsplineOptimizeTrajRebound(straight, 1.0));
  EXPECT_TRUE(straight.isApprox(seed, 1e-9));

  parameters.footprint_length = 1.0;
  parameters.footprint_width = 0.47;
  parameters.footprint_clearance = 0.08;
  const double midpoint_time = (seed.cols() - 3) / 2.0;
  const double yaw = std::atan2(1.0, 1.0);
  const UniformBspline straight_path(straight, 3, 1.0);
  const Vec3 straight_midpoint = straight_path.evaluateDeBoorT(midpoint_time);
  EXPECT_TRUE(map->isFootprintFree(straight_midpoint.head<2>(), 0.0,
                                  parameters.footprint_length + 2.0 * parameters.footprint_clearance,
                                  parameters.footprint_width + 2.0 * parameters.footprint_clearance));
  EXPECT_FALSE(map->isFootprintFree(straight_midpoint.head<2>(), yaw,
                                    parameters.footprint_length, parameters.footprint_width));

  BsplineOptimizer footprint_aware(map, parameters);
  EXPECT_TRUE(footprint_aware.initControlPoints(seed).empty());
  Eigen::MatrixXd adjusted;
  ASSERT_TRUE(footprint_aware.BsplineOptimizeTrajRebound(adjusted, 1.0));
  const UniformBspline adjusted_path(adjusted, 3, 1.0);
  const Vec3 adjusted_midpoint = adjusted_path.evaluateDeBoorT(midpoint_time);
  const Vec3 adjusted_velocity = adjusted_path.getDerivative().evaluateDeBoorT(midpoint_time);
  EXPECT_GT((adjusted_midpoint - corner_obstacle).norm(),
            (straight_midpoint - corner_obstacle).norm() + 0.005);
  EXPECT_TRUE(map->isFootprintFree(adjusted_midpoint.head<2>(),
                                   std::atan2(adjusted_velocity.y(), adjusted_velocity.x()),
                                   parameters.footprint_length, parameters.footprint_width));
}

TEST_F(CorePlanning, FreshGlobalSeedProducesAFreeLocalPath)
{
  PlannerManager planner(map);
  EXPECT_FALSE(planner.reboundReplanFromGlobal());
  EXPECT_FALSE(planner.reboundReplan(start, Vec3(2, 0, 0), Vec3::Zero(), goal, Vec3::Zero()));
  ASSERT_TRUE(planner.planGlobalTraj(start, goal));
  ASSERT_TRUE(planner.reboundReplanFromGlobal());
  expectFreePath(planner.sampleLocalPath(0.02));
}

TEST_F(CorePlanning, ResetClearsRawAndInflatedOccupancy)
{
  map->insertPointCloud({obstacle, obstacle + Vec3(0.1, 0.0, 0.0)});
  ASSERT_EQ(map->getInflateOccupancy(obstacle), 1);
  map->reset();
  EXPECT_EQ(map->getOccupancy(obstacle), 0);
  EXPECT_EQ(map->getInflateOccupancy(obstacle), 0);
  EXPECT_TRUE(std::isinf(map->getSignedDistance(obstacle)));
  EXPECT_TRUE(map->isSegmentFree(start, goal));

  map->insertPointCloud({obstacle});
  EXPECT_EQ(map->getInflateOccupancy(obstacle), 1);
}

TEST_F(CorePlanning, NonFinitePointsAreIgnored)
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  map->insertPointCloud({Vec3(nan, 0, 0), Vec3(0, inf, 0), Vec3(0, 0, -inf)});
  EXPECT_TRUE(map->isSegmentFree(start, goal));
  EXPECT_TRUE(std::isinf(map->getSignedDistance(obstacle)));
  map->insertPointCloud({Vec3(nan, 0, 0), obstacle});
  EXPECT_EQ(map->getOccupancy(obstacle), 1);
  EXPECT_EQ(map->getOccupancy(Vec3(nan, 0, 0)), -1);
}

TEST_F(CorePlanning, SoftCostClampsMaxMergesAndResets)
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  const Vec3 ground(0.05, 0.05, 0.0);
  const Vec3 outside(4.0, 0.05, 0.0);
  EXPECT_DOUBLE_EQ(map->getSoftCost(ground), 0.0);
  map->setSoftCost(ground, -0.5);
  EXPECT_DOUBLE_EQ(map->getSoftCost(ground), 0.0);
  map->setSoftCost(ground, 0.6);
  map->setSoftCost(ground + Vec3(0.01, 0.01, 0.0), 0.4);
  map->setSoftCost(ground, nan);
  map->setSoftCost(ground, inf);
  map->setSoftCost(outside, 1.0);
  map->setSoftCost({nan, 0.05, 0.0}, 1.0);
  EXPECT_DOUBLE_EQ(map->getSoftCost(ground), 0.6);
  EXPECT_DOUBLE_EQ(map->getSoftCost(outside), 0.0);
  EXPECT_DOUBLE_EQ(map->getSoftCost({3.95, 0.05, 0.0}), 0.0);
  EXPECT_DOUBLE_EQ(map->getSoftCost({nan, 0.05, 0.0}), 0.0);
  map->setSoftCost(ground, 1.5);
  EXPECT_DOUBLE_EQ(map->getSoftCost(ground), 1.0);
  EXPECT_EQ(map->getOccupancy(ground), 0);
  EXPECT_EQ(map->getInflateOccupancy(ground), 0);
  map->reset();
  EXPECT_DOUBLE_EQ(map->getSoftCost(ground), 0.0);
}

TEST(LocalGridMapSoftCost, InterpolatesGroundLayerAndReturnsAnalyticGradient)
{
  GridMapParameters parameters;
  parameters.min_bound = {0.0, 0.0, -1.0};
  parameters.max_bound = {2.5, 2.0, 1.0};
  parameters.resolution = 1.0;
  LocalGridMap map(parameters);
  map.setSoftCost({1.5, 0.5, 0.0}, 0.1);
  map.setSoftCost({2.25, 0.5, 0.0}, 0.7);
  map.setSoftCost({1.5, 1.5, 0.0}, 0.3);
  map.setSoftCost({2.25, 1.5, 0.0}, 0.5);
  map.setSoftCost({2.25, 1.5, -0.5}, 1.0);

  double cost;
  Eigen::Vector2d gradient;
  ASSERT_TRUE(map.sampleSoftCostBilinear({1.6875, 1.25}, cost, gradient));
  EXPECT_NEAR(cost, 0.325, 1e-12);
  EXPECT_NEAR(gradient.x(), 0.4, 1e-12);
  EXPECT_NEAR(gradient.y(), 0.1, 1e-12);
  ASSERT_TRUE(map.sampleSoftCostBilinear({2.25, 1.5}, cost, gradient));
  EXPECT_DOUBLE_EQ(cost, 0.5);

  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (const auto &xy : {Eigen::Vector2d(0.49, 1.25), Eigen::Vector2d(2.26, 1.25),
                         Eigen::Vector2d(1.5, 1.51), Eigen::Vector2d(1.5, nan)})
  {
    cost = 1.0;
    gradient.setOnes();
    EXPECT_FALSE(map.sampleSoftCostBilinear(xy, cost, gradient));
    EXPECT_DOUBLE_EQ(cost, 0.0);
    EXPECT_TRUE(gradient.isZero());
  }
}

TEST(LocalGridMapFootprint, FitsNarrowCorridorOnlyWhenAligned)
{
  GridMapParameters parameters;
  parameters.min_bound = {-1.01, -1.01, -0.01};
  parameters.max_bound = {1.01, 1.01, 0.01};
  parameters.resolution = 0.02;
  parameters.robot_radius = 0.28;
  LocalGridMap map(parameters);
  std::vector<Vec3> walls;
  // The inner edges of the wall voxels are at y = +/-0.31 m.
  for (int i = -30; i <= 30; ++i)
  {
    walls.emplace_back(i * parameters.resolution, -0.32, 0.0);
    walls.emplace_back(i * parameters.resolution, 0.32, 0.0);
  }
  map.insertPointCloud(walls);
  EXPECT_TRUE(map.isFootprintFree(Eigen::Vector2d::Zero(), 0.0, 1.0, 0.47));
  EXPECT_FALSE(map.isFootprintFree(Eigen::Vector2d::Zero(), std::acos(0.0), 1.0, 0.47));
}

TEST_F(CorePlanning, RotatedFootprintIntersectsOnlyVoxelsInsideItsOutline)
{
  const Eigen::Vector2d center = Eigen::Vector2d::Zero();
  const double yaw = std::acos(-1.0) / 4.0;
  map->insertPointCloud({Vec3(-0.45, 0.45, 0.0), Vec3(0.15, 0.45, 0.35)});
  EXPECT_TRUE(map->isFootprintFree(center, yaw, 1.0, 0.47));

  // The voxel overlaps a rotated corner even though its center is outside the footprint.
  map->insertPointCloud({Vec3(0.15, 0.55, 0.0)});
  EXPECT_TRUE(map->isFootprintFree(center, 0.0, 1.0, 0.47));
  EXPECT_FALSE(map->isFootprintFree(center, yaw, 1.0, 0.47));
}

TEST_F(CorePlanning, FootprintRejectsOutOfBoundsAndInvalidInputs)
{
  const Eigen::Vector2d center(3.6, 0.0);
  EXPECT_TRUE(map->isFootprintFree(center, std::acos(0.0), 1.0, 0.47));
  EXPECT_FALSE(map->isFootprintFree(center, 0.0, 1.0, 0.47));
  EXPECT_FALSE(map->isFootprintFree(center, std::acos(-1.0) / 4.0, 1.0, 0.47));
  const Eigen::Vector2d origin = Eigen::Vector2d::Zero();
  EXPECT_FALSE(map->isFootprintFree(origin, 0.0, 0.0, 0.47));
  EXPECT_FALSE(map->isFootprintFree(origin, 0.0, 1.0, -0.47));
  EXPECT_FALSE(map->isFootprintFree(origin, std::numeric_limits<double>::quiet_NaN(), 1.0, 0.47));
}

TEST_F(CorePlanning, FootprintReportsMostPenetratingVoxel)
{
  const Eigen::Vector2d center = Eigen::Vector2d::Zero();
  EXPECT_FALSE(map->findFootprintObstacle(center, 0.0, 1.0, 0.47).has_value());

  map->insertPointCloud({Vec3(-0.45, 0.05, 0.0), Vec3(0.01, 0.02, 0.0)});
  const auto hit = map->findFootprintObstacle(center, 0.0, 1.0, 0.47);
  ASSERT_TRUE(hit.has_value());
  EXPECT_TRUE(hit->obstacle_point.isApprox(Eigen::Vector2d(0.05, 0.05)));
  EXPECT_LE(hit->clearance, 0.0);
}

TEST_F(CorePlanning, FootprintOccupancyTracksRayClearingAndReset)
{
  const Vec3 ground(0.05, 0.05, 0.0);
  const Vec3 farther(1.15, 0.05, 0.0);
  const Eigen::Vector2d center = Eigen::Vector2d::Zero();
  map->insertPointCloud({obstacle});
  EXPECT_EQ(map->getOccupancy(ground), 0);
  EXPECT_TRUE(map->isFootprintFree(center, 0.0, 1.0, 0.47));

  const Vec3 origin(-1.15, ground.y(), ground.z());
  map->insertPointCloud({ground, farther}, origin);
  EXPECT_EQ(map->getOccupancy(ground), 1);
  EXPECT_FALSE(map->isFootprintFree(center, 0.0, 1.0, 0.47));
  const auto hit = map->findFootprintObstacle(center, 0.0, 1.0, 0.47);
  ASSERT_TRUE(hit);
  EXPECT_TRUE(hit->obstacle_point.isApprox(ground.head<2>()));

  map->insertPointCloud({farther}, origin);
  EXPECT_EQ(map->getOccupancy(ground), 0);
  EXPECT_EQ(map->getOccupancy(farther), 1);
  EXPECT_TRUE(map->isFootprintFree(center, 0.0, 1.0, 0.47));
  EXPECT_FALSE(map->findFootprintObstacle(center, 0.0, 1.0, 0.47));

  map->insertPointCloud({ground});
  map->reset();
  map->insertPointCloud({farther});
  EXPECT_EQ(map->getOccupancy(ground), 0);
  EXPECT_TRUE(map->isFootprintFree(center, 0.0, 1.0, 0.47));
  EXPECT_FALSE(map->findFootprintObstacle(center, 0.0, 1.0, 0.47));
}

TEST_F(CorePlanning, RaycastClearsOldHitsAndPreservesCurrentEndpoints)
{
  struct PointXYZ { float x, y, z; };
  map->insertPointCloud(std::vector<PointXYZ>{{0.05f, 0.05f, 0.35f}});
  ASSERT_EQ(map->getOccupancy(obstacle), 1);

  const Vec3 farther = obstacle + Vec3(0.6, 0.0, 0.0);
  map->insertPointCloud({obstacle, farther}, start);
  ASSERT_EQ(map->getOccupancy(obstacle), 1);
  ASSERT_EQ(map->getOccupancy(farther), 1);

  map->insertPointCloud({farther}, start);
  EXPECT_EQ(map->getOccupancy(obstacle), 0);
  EXPECT_EQ(map->getInflateOccupancy(obstacle), 0);
  EXPECT_EQ(map->getOccupancy(farther), 1);
}

TEST_F(CorePlanning, EmergencyStopHoldsPositionAndFailedSearchClearsPath)
{
  DynAStar search(map);
  ASSERT_EQ(search.search(start, goal), AStarResult::Success);
  map->insertPointCloud({goal});
  EXPECT_EQ(search.search(start, goal), AStarResult::InvalidEndpoints);
  EXPECT_TRUE(search.getPath().empty());

  PlannerManager planner(map);
  ASSERT_TRUE(planner.planEmergencyStop(start));
  const auto path = planner.sampleLocalPath(0.2);
  ASSERT_GT(path.size(), 1u);
  for (const auto &point : path)
    EXPECT_TRUE(point.isApprox(start, 1e-9));
  const auto id = planner.localTrajectory().id;
  EXPECT_FALSE(planner.reboundReplan(start, goal));
  EXPECT_EQ(planner.localTrajectory().id, id);
}

} // namespace
} // namespace elastic_local_planner
