// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <utility>

#include <geometry_msgs/msg/point_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>

#include "bspline_local_planner/node/event_path_state.hpp"
#include "bspline_local_planner/node/path_adapter.hpp"
#include "bspline_local_planner/plan_manage/planner_manager.hpp"

namespace bspline_local_planner
{
namespace
{
using Clock = std::chrono::steady_clock;
using Cloud = sensor_msgs::msg::PointCloud2;
using Odom = nav_msgs::msg::Odometry;
using Path = nav_msgs::msg::Path;
using Point = geometry_msgs::msg::PointStamped;
using Status = diagnostic_msgs::msg::DiagnosticStatus;
using Vec3 = Eigen::Vector3d;

struct OdometrySample
{
  std::int64_t stamp;
  Clock::time_point received;
  Eigen::Isometry3d world_from_body;
  Vec3 body_velocity;
  std::string world_frame;
  std::string child_frame;
};

struct TerrainSample
{
  std::int64_t stamp;
  Clock::time_point received;
  std::vector<TerrainPoint> points;
  Eigen::Isometry3d world_from_cloud;
  std::string world_frame;
};

std::int64_t stampOf(const std_msgs::msg::Header &header)
{
  const auto &stamp = header.stamp;
  return stamp.sec >= 0 && stamp.nanosec < 1000000000u ?
      static_cast<std::int64_t>(stamp.sec) * 1000000000 + stamp.nanosec : 0;
}

bool fresh(std::int64_t stamp, std::int64_t now, double timeout)
{
  const double age = (now - stamp) * 1e-9;
  constexpr double future_tolerance = 0.05;
  return stamp > 0 && age >= -future_tolerance && age <= timeout;
}

bool fresh(Clock::time_point received, Clock::time_point now, double timeout)
{
  return std::chrono::duration<double>(now - received).count() <= timeout;
}

Vec3 positionOf(const geometry_msgs::msg::Point &point)
{
  return {point.x, point.y, point.z};
}

Point makePoint(const std_msgs::msg::Header &header, const Vec3 &position)
{
  Point point;
  point.header = header;
  point.point.x = position.x();
  point.point.y = position.y();
  point.point.z = position.z();
  return point;
}

class PlannerNode : public rclcpp::Node
{
public:
  PlannerNode() : Node("bspline_local_planner_node")
  {
    world_frame_ = declare_parameter<std::string>("world_frame_id", "odom");
    body_frame_ = declare_parameter<std::string>("body_frame_id", "body");
    terrain_timeout_ = positiveParameter("terrain_timeout", 0.3);
    odom_timeout_ = positiveParameter("odom_timeout", 0.5);
    lease_timeout_ = positiveParameter("event_lease_timeout", 1.0);
    horizon_ = positiveParameter("planning_horizon", 3.0);
    goal_tolerance_ = positiveParameter("goal_tolerance", 0.2);
    path_spacing_ = positiveParameter("path_sample_spacing", 0.08);
    const double rate = positiveParameter("replan_rate_hz", 10.0);
    const auto period = std::chrono::duration<double>(1.0 / rate);
    if (period.count() < 1e-9 || period.count() > 3600.0)
      throw std::invalid_argument("replan_rate_hz is outside the timer range");

    terrain_filter_.radius = positiveParameter("local_map_radius", 5.0);
    terrain_filter_.min_height = declare_parameter<double>("terrain_min_height", -1.0);
    terrain_filter_.max_height = declare_parameter<double>("terrain_max_height", 1.0);
    terrain_filter_.obstacle_height_thresh = declare_parameter<double>("obstacle_height_thresh", 0.2);
    const bool publish_crop = declare_parameter<bool>("publish_cloud_crop", false);
    GridMapParameters grid;
    grid.resolution = positiveParameter("map_resolution", 0.12);
    grid.robot_radius = positiveParameter("inflation_radius", 0.56);
    // Every obstacle in the configured height crop occupies the ground column.
    grid.robot_min_height = 0.0;
    grid.robot_max_height = 0.0;
    grid.min_bound = {-terrain_filter_.radius, -terrain_filter_.radius, -grid.resolution / 2};
    grid.max_bound = {terrain_filter_.radius, terrain_filter_.radius, grid.resolution / 2};
    usable_radius_ = terrain_filter_.radius - grid.robot_radius - std::sqrt(2.0) * grid.resolution;
    if (world_frame_.empty() || body_frame_.empty() || world_frame_ == body_frame_ ||
        !std::isfinite(terrain_filter_.min_height) || !std::isfinite(terrain_filter_.max_height) ||
        terrain_filter_.min_height >= terrain_filter_.max_height ||
        !std::isfinite(terrain_filter_.obstacle_height_thresh) ||
        terrain_filter_.obstacle_height_thresh < 0.0 || terrain_filter_.obstacle_height_thresh > 1.0 ||
        horizon_ >= usable_radius_)
      throw std::invalid_argument("Invalid planning frames, terrain crop or planning window");

    PlanParameters plan;
    plan.max_velocity = positiveParameter("max_velocity", 1.0);
    plan.max_acceleration = positiveParameter("max_acceleration", 2.0);
    plan.control_point_spacing = positiveParameter("control_point_spacing", 0.25);
    const int iterations = declare_parameter<int>("optimization_iterations", 40);
    if (iterations <= 0)
      throw std::invalid_argument("optimization_iterations must be positive");
    plan.optimization_iterations = iterations;
    map_ = std::make_shared<LocalGridMap>(grid);
    planner_ = std::make_unique<PlannerManager>(map_, plan);
    max_velocity_ = plan.max_velocity;

    const auto sensor = rclcpp::SensorDataQoS().keep_last(1);
    odom_sub_ = create_subscription<Odom>("/odometry_horizon", sensor,
        [this](const Odom &message) { observeOdometry(message); });
    terrain_sub_ = create_subscription<Cloud>("/terrain_map", sensor,
        [this](Cloud::ConstSharedPtr message) {
          pending_cloud_ = std::move(message);
          cloud_received_ = Clock::now();
        });
    plan_sub_ = create_subscription<Path>("/plan", 5,
        [this](Path::ConstSharedPtr message) { global_path_ = std::move(message); });
    event_plan_sub_ = create_subscription<Path>("/multi_map_nav/event_plan", 5,
        [this](Path::ConstSharedPtr message) { event_path_.observePath(std::move(message)); });
    lease_sub_ = create_subscription<Status>("/multi_map_nav/event_path_lease", 5,
        [this](const Status &message) { event_path_.observeLease(message, Clock::now()); });

    path_pub_ = create_publisher<Path>("/local_path", 5);
    goal_pub_ = create_publisher<Point>("/local_goal", rclcpp::SensorDataQoS());
    body_goal_pub_ = create_publisher<Point>("/local_goal_body", rclcpp::SensorDataQoS());
    if (publish_crop)
      crop_pub_ = create_publisher<Cloud>("/planner_cloud_crop", rclcpp::SensorDataQoS());
    timer_ = create_wall_timer(period, [this] { replan(); });
  }

private:
  double positiveParameter(const std::string &name, double default_value)
  {
    const double value = declare_parameter<double>(name, default_value);
    if (!std::isfinite(value) || value <= 0)
      throw std::invalid_argument(name + " must be finite and positive");
    return value;
  }

  void observeOdometry(const Odom &message)
  {
    const auto stamp = stampOf(message.header);
    const auto transform = worldFromBody(message.pose.pose);
    const std::string &world_frame = message.header.frame_id.empty() ?
        world_frame_ : message.header.frame_id;
    const auto now_stamp = now().nanoseconds();
    if (!fresh(stamp, now_stamp, odom_timeout_) || !transform || world_frame == body_frame_)
      return;
    if (!odometry_.empty() && (odometry_.back().world_frame != world_frame ||
        odometry_.back().child_frame != message.child_frame_id ||
        (odometry_.back().stamp - now_stamp) * 1e-9 > 0.05))
    {
      odometry_.clear();
      terrain_.reset();
    }
    if (!odometry_.empty() && stamp <= odometry_.back().stamp)
      return;

    const auto &velocity = message.twist.twist.linear;
    odometry_.push_back({stamp, Clock::now(), *transform, {velocity.x, velocity.y, velocity.z},
                         world_frame, message.child_frame_id});
    while (odometry_.size() > 1 &&
           (odometry_.size() > 512 || (stamp - odometry_.front().stamp) * 1e-9 > odom_timeout_))
      odometry_.pop_front();
  }

  void updateTerrain(const OdometrySample &odom, std::int64_t now_stamp, Clock::time_point tick)
  {
    if (!pending_cloud_)
      return;
    const auto cloud = std::exchange(pending_cloud_, {});
    const auto stamp = stampOf(cloud->header);
    if (!fresh(stamp, now_stamp, terrain_timeout_) || !fresh(cloud_received_, tick, terrain_timeout_) ||
        (terrain_ && stamp <= terrain_->stamp))
      return;

    Eigen::Isometry3d world_from_cloud = Eigen::Isometry3d::Identity();
    if (cloud->header.frame_id != odom.world_frame)
    {
      if (cloud->header.frame_id.empty() ||
          (cloud->header.frame_id != body_frame_ && cloud->header.frame_id != odom.child_frame))
      {
        terrain_.reset();
        return;
      }
      const auto after = std::lower_bound(odometry_.begin(), odometry_.end(), stamp,
          [](const OdometrySample &sample, std::int64_t time) { return sample.stamp < time; });
      if (after == odometry_.begin() || after == odometry_.end())
      {
        const auto &nearest = after == odometry_.end() ? odometry_.back() : *after;
        if (std::abs(stamp - nearest.stamp) * 1e-9 > odom_timeout_)
        {
          terrain_.reset();
          return;
        }
        world_from_cloud = nearest.world_from_body;
      }
      else
      {
        const auto &before = *std::prev(after);
        const double fraction = static_cast<double>(stamp - before.stamp) / (after->stamp - before.stamp);
        const Eigen::Quaterniond from(before.world_from_body.linear());
        const Eigen::Quaterniond to(after->world_from_body.linear());
        world_from_cloud.linear() = from.slerp(fraction, to).toRotationMatrix();
        world_from_cloud.translation() = (1 - fraction) * before.world_from_body.translation() +
            fraction * after->world_from_body.translation();
      }
    }
    auto points = readTerrain(*cloud);
    if (points)
      terrain_ = TerrainSample{stamp, cloud_received_, std::move(*points), world_from_cloud,
                               odom.world_frame};
    else
      terrain_.reset();
  }

  void publishCrop(const std::vector<TerrainPoint> &obstacles, const std_msgs::msg::Header &header,
                   const Eigen::Isometry3d &body_from_planning)
  {
    if (!crop_pub_ || crop_pub_->get_subscription_count() == 0)
      return;
    Cloud cloud;
    cloud.header = header;
    cloud.height = 1;
    cloud.is_dense = true;
    sensor_msgs::PointCloud2Modifier modifier(cloud);
    using Field = sensor_msgs::msg::PointField;
    modifier.setPointCloud2Fields(4, "x", 1, Field::FLOAT32, "y", 1, Field::FLOAT32,
                                  "z", 1, Field::FLOAT32, "intensity", 1, Field::FLOAT32);
    modifier.resize(obstacles.size());
    if (!obstacles.empty())
    {
      sensor_msgs::PointCloud2Iterator<float> x(cloud, "x"), y(cloud, "y"), z(cloud, "z");
      sensor_msgs::PointCloud2Iterator<float> intensity(cloud, "intensity");
      for (const auto &obstacle : obstacles)
      {
        const Vec3 point = body_from_planning * obstacle.position;
        *x = point.x();
        *y = point.y();
        *z = point.z();
        *intensity = obstacle.intensity;
        ++x;
        ++y;
        ++z;
        ++intensity;
      }
    }
    crop_pub_->publish(cloud);
  }

  bool terrainFresh(const OdometrySample &odom)
  {
    return terrain_ && terrain_->world_frame == odom.world_frame &&
        fresh(terrain_->stamp, now().nanoseconds(), terrain_timeout_) &&
        fresh(terrain_->received, Clock::now(), terrain_timeout_);
  }

  Path planCycle(const std_msgs::msg::Header &header, Clock::time_point tick)
  {
    Path output;
    output.header = header;
    const auto stamp = stampOf(header);
    if (odometry_.empty())
      return output;
    const auto &odom = odometry_.back();
    if (!fresh(odom.stamp, stamp, odom_timeout_) || !fresh(odom.received, tick, odom_timeout_))
      return output;

    updateTerrain(odom, stamp, tick);
    const auto leased_path = event_path_.usable(tick, lease_timeout_);
    if (odom.world_frame != adapted_frame_)
    {
      global_reference_ = {};
      event_reference_ = {};
      adapted_path_.reset();
      adapted_frame_ = odom.world_frame;
    }
    const auto active_path = leased_path ? leased_path : global_path_;
    auto &reference = leased_path ? event_reference_ : global_reference_;
    if (active_path != adapted_path_)
    {
      reference.update(active_path ? *active_path : Path{}, odom.world_frame);
      adapted_path_ = active_path;
    }
    const auto target = reference.select(odom.world_from_body.translation(), horizon_, goal_tolerance_);
    if (!target || target->reached || !terrainFresh(odom))
      return output;

    const Eigen::Isometry3d world_from_planning = worldFromLevelBody(odom.world_from_body);
    const Eigen::Isometry3d planning_from_world = world_from_planning.inverse();
    Vec3 goal = planning_from_world * target->position;
    goal.z() = 0.0;
    const double distance = goal.norm();
    if (!std::isfinite(distance) || distance < 1e-8)
      return output;
    // When recovering far from a route, keep the connector inside observed terrain.
    if (distance > horizon_)
      goal *= horizon_ / distance;
    auto world_header = header;
    world_header.frame_id = odom.world_frame;
    goal_pub_->publish(makePoint(world_header, world_from_planning * goal));
    body_goal_pub_->publish(makePoint(header, goal));

    const auto obstacles = cropObstacles(terrain_->points, planning_from_world * terrain_->world_from_cloud,
                                         terrain_filter_);
    publishCrop(obstacles, header, odom.world_from_body.inverse() * world_from_planning);
    std::vector<Vec3> occupied;
    occupied.reserve(obstacles.size());
    for (const auto &obstacle : obstacles)
      occupied.emplace_back(obstacle.position.x(), obstacle.position.y(), 0.0);
    map_->reset();
    map_->insertPointCloud(occupied);

    Vec3 velocity = planning_from_world.linear() * odom.world_from_body.linear() * odom.body_velocity;
    velocity.z() = 0.0;
    if (!velocity.allFinite() || velocity.norm() > max_velocity_)
      velocity.setZero();
    const Vec3 start = Vec3::Zero();
    const auto sample = [&]() {
      auto candidate = sampleBodyPath(planner_->localTrajectory().position,
                                      Eigen::Isometry3d::Identity(), header, path_spacing_);
      Vec3 last = start;
      for (const auto &pose : candidate.poses)
      {
        const Vec3 point = positionOf(pose.pose.position);
        // Downstream consumers join samples with straight segments.
        if (point.norm() >= usable_radius_ || !map_->isSegmentFree(last, point))
          return output;
        last = point;
      }
      return candidate.poses.size() > 1 ? candidate : output;
    };
    if (planner_->reboundReplan(start, velocity, Vec3::Zero(), goal, Vec3::Zero()))
      output = sample();
    if (output.poses.empty() && planner_->planGlobalTraj(start, goal) &&
        planner_->reboundReplanFromGlobal())
      output = sample();

    if (!terrainFresh(odom) || !fresh(odom.stamp, now().nanoseconds(), odom_timeout_) ||
        !fresh(odom.received, Clock::now(), odom_timeout_) ||
        (leased_path && !event_path_.usable(Clock::now(), lease_timeout_)))
      output.poses.clear();
    RCLCPP_DEBUG(get_logger(), "Planning cycle %.3f ms (%zu poses)",
                 std::chrono::duration<double, std::milli>(Clock::now() - tick).count(),
                 output.poses.size());
    return output;
  }

  void replan()
  {
    std_msgs::msg::Header header;
    header.stamp = now();
    header.frame_id = body_frame_;
    const auto tick = Clock::now();
    try
    {
      path_pub_->publish(planCycle(header, tick));
    }
    catch (const std::exception &error)
    {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "Planning failed: %s", error.what());
      Path stopped;
      stopped.header = header;
      path_pub_->publish(stopped);
    }
  }

  std::string world_frame_, body_frame_;
  double terrain_timeout_, odom_timeout_, lease_timeout_, horizon_, goal_tolerance_, path_spacing_;
  double usable_radius_, max_velocity_;
  TerrainFilter terrain_filter_;
  LocalGridMap::Ptr map_;
  std::unique_ptr<PlannerManager> planner_;
  std::deque<OdometrySample> odometry_;
  Cloud::ConstSharedPtr pending_cloud_;
  Clock::time_point cloud_received_{};
  std::optional<TerrainSample> terrain_;
  EventPathState event_path_;
  Path::ConstSharedPtr global_path_, adapted_path_;
  std::string adapted_frame_;
  ReferencePath global_reference_, event_reference_;

  rclcpp::Subscription<Odom>::SharedPtr odom_sub_;
  rclcpp::Subscription<Cloud>::SharedPtr terrain_sub_;
  rclcpp::Subscription<Path>::SharedPtr plan_sub_, event_plan_sub_;
  rclcpp::Subscription<Status>::SharedPtr lease_sub_;
  rclcpp::Publisher<Path>::SharedPtr path_pub_;
  rclcpp::Publisher<Point>::SharedPtr goal_pub_, body_goal_pub_;
  rclcpp::Publisher<Cloud>::SharedPtr crop_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};
}  // namespace
}  // namespace bspline_local_planner

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  try
  {
    rclcpp::spin(std::make_shared<bspline_local_planner::PlannerNode>());
  }
  catch (const std::exception &error)
  {
    RCLCPP_FATAL(rclcpp::get_logger("bspline_local_planner_node"), "%s", error.what());
    rclcpp::shutdown();
    return EXIT_FAILURE;
  }
  rclcpp::shutdown();
  return EXIT_SUCCESS;
}
