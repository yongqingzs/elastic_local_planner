// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <limits>
#include <utility>

#include <gtest/gtest.h>

#include "elastic_local_planner/node/motion_block_monitor.hpp"
#include "elastic_local_planner/node/event_path_state.hpp"
#include "elastic_local_planner/node/path_adapter.hpp"

namespace elastic_local_planner
{
namespace
{
using Vec3 = Eigen::Vector3d;
using Path = nav_msgs::msg::Path;
using Status = diagnostic_msgs::msg::DiagnosticStatus;

Path makePath(std::initializer_list<Vec3> points)
{
  Path path;
  path.header.frame_id = "odom";
  for (const auto &point : points)
  {
    auto &pose = path.poses.emplace_back();
    pose.pose.position.x = point.x();
    pose.pose.position.y = point.y();
    pose.pose.position.z = point.z();
  }
  return path;
}

TEST(PathAdapter, OdometryPoseTransformsWithAndWithoutTilt)
{
  geometry_msgs::msg::Pose pose;
  pose.position.x = 3.0;
  pose.position.y = 4.0;
  pose.position.z = 1.0;
  const Eigen::Quaterniond rotation(Eigen::AngleAxisd(std::acos(-1) / 2, Vec3::UnitZ()) *
                                    Eigen::AngleAxisd(0.3, Vec3::UnitX()));
  pose.orientation.x = rotation.x() * 2;
  pose.orientation.y = rotation.y() * 2;
  pose.orientation.z = rotation.z() * 2;
  pose.orientation.w = rotation.w() * 2;
  const auto world = worldFromBody(pose);
  ASSERT_TRUE(world);
  const Vec3 body_point(2.0, 0.5, -0.2);
  const Vec3 world_point = *world * body_point;
  EXPECT_TRUE(world_point.isApprox(rotation * body_point + Vec3(3, 4, 1)));
  EXPECT_TRUE((world->inverse() * world_point).isApprox(body_point));
  const auto level = worldFromLevelBody(*world);
  EXPECT_TRUE((level * body_point).isApprox(Vec3(2.5, 6.0, 0.8)));
  pose.orientation = geometry_msgs::msg::Quaternion{};
  pose.orientation.w = 0.0;
  EXPECT_FALSE(worldFromBody(pose));
}

TEST(PathAdapter, CropsByHeightRadiusAndLowTraversability)
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<TerrainPoint> points{
    {{1.0, 0, -0.4}, 0.1}, {{1.0, 0, 0.3}, 0.2}, {{1.0, 0, 0.0}, 0.9},
    {{1.0, 0, 1.0}, 0.0}, {{1.0, 0, -1.1}, 0.0}, {{5.5, 0, 0}, 0.0},
    {{nan, 0, 0}, 0.1}, {{1.0, 0, 0}, nan}};
  Eigen::Isometry3d local = Eigen::Isometry3d::Identity();
  local.translation().x() = -0.5;
  TerrainFilter filter;
  filter.min_obstacle_neighbors = 0;
  const auto obstacles = cropObstacles(points, local, filter);
  ASSERT_EQ(obstacles.size(), 1u);
  EXPECT_TRUE(obstacles.front().position.isApprox(Vec3(0.5, 0, -0.4)));
  EXPECT_DOUBLE_EQ(obstacles.front().intensity, 0.1);
}

TEST(PathAdapter, RejectsIsolatedObstaclesAndKeepsClustersAcrossCells)
{
  const std::vector<TerrainPoint> points{
    {{1.0, 0.0, 0.0}, 0.05}, {{1.02, 0.0, 0.0}, 0.7},
    {{-0.19, -0.01, -0.3}, 0.05}, {{-0.17, 0.01, 0.3}, 0.1}};
  const auto transform = Eigen::Isometry3d::Identity();
  TerrainFilter filter;
  const auto obstacles = cropObstacles(points, transform, filter);
  ASSERT_EQ(obstacles.size(), 2u);
  EXPECT_TRUE(obstacles[0].position.isApprox(points[2].position));
  EXPECT_TRUE(obstacles[1].position.isApprox(points[3].position));

  filter.min_obstacle_neighbors = 2;
  EXPECT_TRUE(cropObstacles(points, transform, filter).empty());
  filter.neighbor_radius = 0.0;
  EXPECT_EQ(cropObstacles(points, transform, filter).size(), 3u);
}

TEST(PathAdapter, CropsSoftCostsByTraversabilityHeightAndRadius)
{
  TerrainFilter filter;
  filter.cost_traversity_thresh = 0.8;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<TerrainPoint> points{
    {{1.0, 0, 0.0}, 0.19}, {{1.0, 0, 0.0}, 0.2}, {{2.0, 0, 0.5}, 0.79},
    {{1.0, 0, 0.0}, 0.8}, {{1.0, 0, 0.0}, 1.0},
    {{1.0, 0, 0.75}, 0.5}, {{1.0, 0, -1.25}, 0.5}, {{0.5, 5.0, 0.0}, 0.5},
    {{nan, 0, 0.0}, 0.5}, {{1.0, 0, 0.0}, nan}};
  Eigen::Isometry3d local = Eigen::Isometry3d::Identity();
  local.translation() = Vec3(-0.5, 0.0, 0.25);

  const auto costs = cropSoftCostPoints(points, local, filter);
  ASSERT_EQ(costs.size(), 2u);
  EXPECT_TRUE(costs[0].position.isApprox(Vec3(0.5, 0, 0.25)));
  EXPECT_DOUBLE_EQ(costs[0].intensity, 0.2);
  EXPECT_TRUE(costs[1].position.isApprox(Vec3(1.5, 0, 0.75)));
  EXPECT_DOUBLE_EQ(costs[1].intensity, 0.79);
  filter.cost_traversity_thresh = filter.obstacle_height_thresh;
  EXPECT_TRUE(cropSoftCostPoints(points, local, filter).empty());
}

TEST(PathAdapter, AcceptsIdentityAlignedGlobalFrames)
{
  ReferencePath reference;
  auto path = makePath({{0, 0, 0}, {1, 0, 0}});
  for (const auto &[frame, world_frame] : {std::pair{"map", "world"},
                                         std::pair{"world", "map"},
                                         std::pair{"odom", "world"}})
  {
    SCOPED_TRACE(frame);
    path.header.frame_id = frame;
    path.poses.back().header.frame_id = frame;
    EXPECT_TRUE(sameGlobalFrame(frame, world_frame));
    EXPECT_TRUE(reference.update(path, world_frame));
  }

  for (const char *frame : {"other", "body", "horizon"})
  {
    SCOPED_TRACE(frame);
    EXPECT_FALSE(sameGlobalFrame(frame, "world"));
    path.header.frame_id = frame;
    path.poses.back().header.frame_id = "world";
    EXPECT_FALSE(reference.update(path, "world"));
    path.header.frame_id = "world";
    path.poses.back().header.frame_id = frame;
    EXPECT_FALSE(reference.update(path, "world"));
  }
  EXPECT_TRUE(sameGlobalFrame("", "world"));
  EXPECT_TRUE(sameGlobalFrame("other", "other"));
  EXPECT_FALSE(sameGlobalFrame("world", "other"));
}

TEST(PathAdapter, ProjectsOnSegmentsAndKeepsForwardProgress)
{
  ReferencePath reference;
  const auto path = makePath({{0, 0, 0}, {2, 0, 0}, {2, 0, 0}, {2, 4, 0}});
  ASSERT_TRUE(reference.update(path, "odom"));
  const auto target = reference.select({1.5, 0.3, 0}, 1.5, 0.2);
  ASSERT_TRUE(target);
  EXPECT_TRUE(target->position.isApprox(Vec3(2, 1, 0)));
  EXPECT_NEAR(target->closest_arc, 1.5, 1e-9);
  EXPECT_FALSE(target->reached);

  ASSERT_TRUE(reference.update(path, "odom"));
  const auto behind = reference.select({0, 0, 0}, 1.5, 0.2);
  ASSERT_TRUE(behind);
  EXPECT_DOUBLE_EQ(behind->closest_arc, target->closest_arc);
  const auto clipped = reference.select({2.1, 3.9, 0.5}, 1.5, 0.2);
  ASSERT_TRUE(clipped);
  EXPECT_DOUBLE_EQ(clipped->closest_arc, 5.5);
  EXPECT_FALSE(clipped->reached);

  const auto end = reference.select({2.1, 3.9, 0.5}, 1.5, 0.2);
  ASSERT_TRUE(end);
  EXPECT_TRUE(end->reached);
  EXPECT_TRUE(end->position.isApprox(Vec3(2, 4, 0)));
  EXPECT_FALSE(reference.update(path, "other"));
  EXPECT_FALSE(reference.select(Vec3::Zero(), 1.0, 0.2));
}

TEST(PathAdapter, TracksLocalFloorAndRequiresTerminalHeight)
{
  ReferencePath reference;
  const auto route = makePath({{0, 0, 0}, {0, 5, 0}, {3, 5, 3}, {0, 0, 3}});
  ASSERT_TRUE(reference.update(route, "odom"));

  const auto start = reference.select({0.1, 0, 0}, 3.0, 0.2);
  ASSERT_TRUE(start);
  EXPECT_DOUBLE_EQ(start->closest_arc, 0.0);
  EXPECT_TRUE(start->position.isApprox(Vec3(0, 3, 0)));
  EXPECT_FALSE(start->final_approach);
  EXPECT_FALSE(start->reached);

  const auto wrong_height = reference.select({0, 0, 0}, 20.0, 0.2);
  ASSERT_TRUE(wrong_height);
  EXPECT_FALSE(wrong_height->final_approach);
  EXPECT_FALSE(wrong_height->reached);

  // No compatible projection in the local window. Recover on the upper floor.
  const auto upper = reference.select({0.3, 0.5, 3}, 3.0, 0.2);
  ASSERT_TRUE(upper);
  EXPECT_TRUE(upper->final_approach);
  EXPECT_FALSE(upper->reached);
  const auto end = reference.select({0, 0, 3}, 3.0, 0.2);
  ASSERT_TRUE(end);
  EXPECT_TRUE(end->final_approach);
  EXPECT_TRUE(end->reached);

  const auto below_end = reference.select({0, 0, 0}, 3.0, 0.2);
  ASSERT_TRUE(below_end);
  EXPECT_FALSE(below_end->final_approach);
  EXPECT_FALSE(below_end->reached);
}

TEST(PathAdapter, NearEndpointOfLoopStillTracksTheStart)
{
  ReferencePath reference;
  ASSERT_TRUE(reference.update(makePath({{0, 0, 0}, {2, 0, 0}, {0, 0, 0}}), "odom"));
  const auto target = reference.select(Vec3::Zero(), 1.0, 0.2);
  ASSERT_TRUE(target);
  EXPECT_FALSE(target->reached);
  EXPECT_TRUE(target->position.isApprox(Vec3(1, 0, 0)));
}

TEST(PathAdapter, SamplesUniformDistancesAndBodyTangentYaw)
{
  Eigen::MatrixXd controls(3, 7);
  controls.setZero();
  controls.row(0) << 0, 0, 0, 1, 2, 2, 2;
  const UniformBspline spline(controls, 3, 1.0);
  Eigen::Isometry3d body = Eigen::Isometry3d::Identity();
  body.linear() = Eigen::AngleAxisd(std::acos(-1) / 2, Vec3::UnitZ()).toRotationMatrix();
  body.translation().x() = 0.5;
  std_msgs::msg::Header header;
  header.frame_id = "body";
  header.stamp.sec = 12;
  const auto path = sampleBodyPath(spline, body, header, 0.21);
  ASSERT_EQ(path.poses.size(), 11u);
  EXPECT_EQ(path.header, header);
  EXPECT_NEAR(path.poses.front().pose.position.y, 0.0, 1e-8);
  EXPECT_NEAR(path.poses.back().pose.position.y, 2.0, 1e-8);
  for (std::size_t i = 0; i < path.poses.size(); ++i)
  {
    const auto &pose = path.poses[i];
    EXPECT_EQ(pose.header, header);
    EXPECT_NEAR(pose.pose.position.x, 0.5, 1e-8);
    EXPECT_NEAR(pose.pose.position.y, i * 0.2, 1e-3);
    EXPECT_NEAR(pose.pose.orientation.z, std::sqrt(0.5), 1e-8);
    EXPECT_NEAR(pose.pose.orientation.w, std::sqrt(0.5), 1e-8);
  }
  EXPECT_TRUE(sampleBodyPath(UniformBspline{}, body, header, 0.2).poses.empty());
}

TEST(PathAdapter, AcceptsForwardPathsWithModerateDetours)
{
  const Vec3 goal(3.0, 0.0, 0.0);
  EXPECT_TRUE(isReasonableGoalPath(makePath({Vec3::Zero(), {1.5, 0, 0}, goal}), goal));
  EXPECT_TRUE(isReasonableGoalPath(
      makePath({Vec3::Zero(), {0.8, 0.6, 0}, {1.8, 0.9, 0}, goal}), goal));

  const Vec3 close_goal(1.0, 0.0, 0.0);
  EXPECT_TRUE(isReasonableGoalPath(
      makePath({Vec3::Zero(), {-0.25, 0.1, 0}, {0.1, 0.2, 0}, close_goal}), close_goal));
}

TEST(PathAdapter, RejectsLongDetoursWithoutRearSetbacks)
{
  const Vec3 goal(3.0, 0.0, 0.0);
  EXPECT_FALSE(isReasonableGoalPath(makePath({Vec3::Zero(), {1.5, 2.1, 0}, goal}), goal));

  const Vec3 loop_goal(2.9, 0.0, 0.0);
  // This detour covers about 6.8 m while staying ahead of the robot.
  EXPECT_FALSE(isReasonableGoalPath(
      makePath({Vec3::Zero(), {0.6, 2.1, 0}, {1.8, 2.1, 0}, {2.4, -0.55, 0}, loop_goal}),
      loop_goal));
}

TEST(PathAdapter, RejectsLargeRearSetbackWithinLengthLimit)
{
  const Vec3 goal(3.0, 0.0, 0.0);
  EXPECT_FALSE(isReasonableGoalPath(makePath({Vec3::Zero(), {-0.8, 0, 0}, goal}), goal));
}

TEST(PathAdapter, AcceptsTurnaroundForGoalBehindRobot)
{
  const Vec3 goal(-2.8, 0.6, 0.0);
  EXPECT_TRUE(isReasonableGoalPath(
      makePath({Vec3::Zero(), {0.4, 0.4, 0}, {-0.7, 1.0, 0}, goal}), goal));
}

Status lease(std::string state, std::string revision, std::string session = "session-a",
             std::string segment = "3")
{
  Status message;
  message.name = "event_replanning";
  message.message = std::move(state);
  for (const auto &entry : {std::pair{"task_id", std::string("2")},
                            std::pair{"segment_id", segment}, std::pair{"session_id", session},
                            std::pair{"revision", revision}})
  {
    auto &value = message.values.emplace_back();
    value.key = entry.first;
    value.value = entry.second;
  }
  return message;
}

Path::ConstSharedPtr eventPlan(unsigned revision)
{
  auto path = std::make_shared<Path>(makePath({{0, 0, 0}, {1, 0, 0}}));
  path->header.stamp.nanosec = revision;
  return path;
}

TEST(EventPathState, MatchesRevisionInEitherOrderAndExpires)
{
  using namespace std::chrono_literals;
  const auto now = EventPathState::Clock::now();
  EventPathState state;
  const auto first = eventPlan(42);
  state.observePath(first);
  EXPECT_FALSE(state.usable(now, 1.0));
  state.observeLease(lease("tracking", "41"), now);
  EXPECT_FALSE(state.usable(now, 1.0));
  state.observeLease(lease("tracking", "42"), now);
  EXPECT_EQ(state.usable(now, 1.0), first);
  state.observeLease(lease("tracking", "42", "wrong-session"), now + 500ms);
  EXPECT_FALSE(state.usable(now + 1100ms, 1.0));
  state.observeLease(lease("tracking", "42"), now + 1100ms);
  EXPECT_EQ(state.usable(now + 1100ms, 1.0), first);
  state.observeLease(lease("tracking", "43"), now + 1200ms);
  EXPECT_FALSE(state.usable(now + 1200ms, 1.0));
  const auto next = eventPlan(43);
  state.observePath(next);
  EXPECT_EQ(state.usable(now + 1200ms, 1.0), next);
}

TEST(EventPathState, WaitingStoppingAndNewOwnershipRejectOldRevisions)
{
  const auto now = EventPathState::Clock::now();
  EventPathState state;
  state.observeLease(lease("tracking", "42"), now);
  state.observePath(eventPlan(42));
  ASSERT_TRUE(state.usable(now, 1.0));
  state.observeLease(lease("tracking", "43malformed"), now);
  state.observeLease(lease("stopped", "41"), now);
  EXPECT_TRUE(state.usable(now, 1.0));
  state.observeLease(lease("waiting", "42"), now);
  EXPECT_FALSE(state.usable(now, 1.0));
  state.observeLease(lease("stopped", "42"), now);
  state.observeLease(lease("tracking", "42"), now);
  state.observePath(eventPlan(42));
  EXPECT_FALSE(state.usable(now, 1.0));
  state.observeLease(lease("tracking", "43", "session-b", "4"), now);
  state.observePath(eventPlan(43));
  const auto current = state.usable(now, 1.0);
  ASSERT_TRUE(current);
  state.observeLease(lease("stopped", "44"), now);
  EXPECT_EQ(state.usable(now, 1.0), current);
}

TEST(EventPathState, BlockageAcknowledgementIsIndependentOfDetourHold)
{
  const auto now = EventPathState::Clock::now();
  EventPathState state;
  auto message = lease("tracking", "42");
  message.values.emplace_back().set__key("blockage_stamp_ns").set__value("11");
  message.values.emplace_back().set__key("detour_hold_stamp_ns").set__value("12");
  state.observeLease(message, now);
  EXPECT_EQ(state.blockageStamp(), 11);
  message.values.back().value = "invalid";
  message.values[message.values.size() - 2].value = "13";
  state.observeLease(message, now);
  EXPECT_EQ(state.blockageStamp(), 11);
}

}  // namespace
}  // namespace elastic_local_planner

TEST(MotionBlockMonitor, ConfirmsFailuresAndResetsProgress)
{
  elastic_local_planner::MotionBlockMonitor monitor;
  using Block = elastic_local_planner::MotionBlock;
  EXPECT_EQ(monitor.observe(0, 0, 0, false), Block::NONE);
  EXPECT_EQ(monitor.observe(2, 0, 0, false), Block::NONE);
  EXPECT_EQ(monitor.observe(3, 0, 0, false), Block::NO_PATH);
  EXPECT_EQ(monitor.observe(4, 0, 0, true), Block::NONE);
  EXPECT_EQ(monitor.observe(7.9, 0, 0, true), Block::NONE);
  EXPECT_EQ(monitor.observe(8, 0, 0, true), Block::LOW_MOTION);
  EXPECT_EQ(monitor.observe(8.5, 0.11, 0, true), Block::NONE);
  EXPECT_EQ(monitor.observe(10, 0.11, 0, false), Block::NONE);
  monitor.reset();
  EXPECT_EQ(monitor.observe(100, 0.11, 0, true), Block::NONE);
}
