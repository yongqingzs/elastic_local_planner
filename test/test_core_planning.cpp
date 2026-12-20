// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "bspline_local_planner/plan_manage/planner_manager.hpp"

namespace bspline_local_planner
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
} // namespace bspline_local_planner
