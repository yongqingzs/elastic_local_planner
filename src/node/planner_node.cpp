// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <utility>

#include <example_interfaces/srv/set_bool.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <inspection_interfaces/srv/local_planner_configure.hpp>
#include <inspection_interfaces/srv/navigation_task.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rcl_interfaces/srv/set_parameters.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/int32.hpp>
#include <std_msgs/msg/u_int8.hpp>

#include "elastic_local_planner/node/dynamic_safety_gate.hpp"
#include "elastic_local_planner/node/event_path_state.hpp"
#include "elastic_local_planner/node/localization_health.hpp"
#include "elastic_local_planner/node/mode_command.hpp"
#include "elastic_local_planner/node/motion_block_monitor.hpp"
#include "elastic_local_planner/node/navigation_goal_state_json.hpp"
#include "elastic_local_planner/node/path_adapter.hpp"
#include "elastic_local_planner/node/xy_cell.hpp"
#include "elastic_local_planner/plan_manage/planner_manager.hpp"

namespace elastic_local_planner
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
using Configure = inspection_interfaces::srv::LocalPlannerConfigure;
using NavigationTask = inspection_interfaces::srv::NavigationTask;
using ObstaclePolicy = rcl_interfaces::srv::SetParametersAtomically;
using EventConfig = rcl_interfaces::srv::SetParameters;
using ClearLocal = example_interfaces::srv::SetBool;
using Header = std_msgs::msg::Header;
using Health = diagnostic_msgs::msg::DiagnosticArray;
using Bool = std_msgs::msg::Bool;
using Gait = std_msgs::msg::Int32;
using String = std_msgs::msg::String;
using UInt8 = std_msgs::msg::UInt8;

// The follower wire protocol uses FINISHED for both terminal outcomes.
enum class NavigationState {IDLE, RUNNING, SUCCEEDED, FAILED};

double seconds(Clock::time_point time)
{
  return std::chrono::duration<double>(time.time_since_epoch()).count();
}

double yawOf(const Eigen::Isometry3d &pose)
{
  return std::atan2(pose.linear()(1, 0), pose.linear()(0, 0));
}

struct OdometrySample
{
  std::int64_t stamp;
  Clock::time_point received;
  Eigen::Isometry3d world_from_body;
  std::string world_frame;
  std::string child_frame;
  Vec3 linear_velocity;
  Vec3 angular_velocity;
};

struct MotionBlockInfo
{
  bool blocked = false;
  bool stationary_only = false;
  int sweep_step = -1;
  Eigen::Vector2d velocity = Eigen::Vector2d::Zero();
  double yaw_rate = 0.0;
  std::optional<FootprintHit> hit;
};

constexpr double obstacle_cell_size = 0.05;

struct TerrainObservation
{
  std::int64_t stamp;
  Vec3 origin;
  double max_range{0.0};
  std::unordered_set<XYCell, XYCellHash> obstacle_cells;
};

struct TerrainSample
{
  std::int64_t stamp;
  Clock::time_point received;
  std::vector<TerrainPoint> points;
  Eigen::Isometry3d world_from_cloud;
  std::string cloud_frame;
  std::string world_frame;
  std::optional<TerrainObservation> observation;
};

struct CommittedPath
{
  Path path;
  Path::ConstSharedPtr reference;
  Eigen::Isometry3d world_from_planning;
  Clock::time_point created;
  std::string world_frame, event_session;
  bool terminal;
};

struct BlockageObservation
{
  std::vector<TerrainPoint> points;
  Vec3 direction;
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
  PlannerNode() : Node("elastic_local_planner_node")
  {
    world_frame_ = declare_parameter<std::string>("world_frame_id", "odom");
    body_frame_ = declare_parameter<std::string>("body_frame_id", "body");
    terrain_timeout_ = positiveParameter("terrain_timeout", 0.3);
    odom_timeout_ = positiveParameter("odom_timeout", 0.5);
    lease_timeout_ = positiveParameter("event_lease_timeout", 1.0);
    horizon_ = positiveParameter("planning_horizon", 3.0);
    goal_tolerance_ = positiveParameter("goal_tolerance", 0.2);
    max_vertical_distance_ = nonnegativeParameter("max_vertical_distance", 1.2);
    path_spacing_ = positiveParameter("path_sample_spacing", 0.08);
    const double rate = positiveParameter("replan_rate_hz", 10.0);
    replan_period_ = 1.0 / rate;
    const auto period = std::chrono::duration<double>(replan_period_);
    if (period.count() < 1e-9 || period.count() > 3600.0)
      throw std::invalid_argument("replan_rate_hz is outside the timer range");
    min_replan_period_ = nonnegativeParameter("min_replan_period", 0.05);
    planning_budget_ = positiveParameter("planning_budget", 0.07);
    path_reuse_timeout_ = nonnegativeParameter("path_reuse_timeout", 0.45);
    terminal_approach_fallback_ = declare_parameter<bool>("terminal_approach_fallback", true);

    terrain_filter_.radius = positiveParameter("local_map_radius", 5.0);
    terrain_filter_.min_height = declare_parameter<double>("terrain_min_height", -1.0);
    terrain_filter_.max_height = declare_parameter<double>("terrain_max_height", 1.0);
    terrain_filter_.obstacle_height_thresh = declare_parameter<double>("obstacle_height_thresh", 0.2);
    terrain_filter_.cost_traversity_thresh = declare_parameter<double>("cost_traversity_thresh", 1.0);
    terrain_filter_.min_obstacle_neighbors = declare_parameter<int>("obstacle_min_neighbors", 1);
    terrain_filter_.neighbor_radius = nonnegativeParameter("obstacle_neighbor_radius", 0.18);
    dynamic_obstacle_margin_ = nonnegativeParameter("dynamic_obstacle_margin", 0.35);
    dynamic_obstacle_max_age_ = nonnegativeParameter("dynamic_obstacle_max_age", 0.35);
    require_health_ = declare_parameter<bool>("localization_health_enabled", true);
    health_timeout_ = positiveParameter("localization_health_timeout", 0.2);
    guard_.enabled = declare_parameter<bool>("dynamic_safety_guard_enabled", false);
    const std::string stop_topic = "/intent_safety_guard/stop_request";
    const auto guard_topic = declare_parameter<std::string>("dynamic_safety_guard_topic", stop_topic);
    guard_requests_stop_ = declare_parameter<bool>("dynamic_safety_guard_true_means_stop",
                                                   guard_topic == stop_topic);
    guard_.timeout = positiveParameter("dynamic_safety_guard_timeout", 0.5);
    guard_.fail_closed = declare_parameter<bool>("dynamic_safety_guard_fail_closed", false);
    monitor_enabled_ = declare_parameter<bool>("motion_block_enabled", true);
    monitor_.startup_grace = positiveParameter("motion_block_startup_grace", 2.0);
    monitor_.no_path_timeout = positiveParameter("motion_block_no_path_timeout", 3.0);
    monitor_.progress_timeout = positiveParameter("motion_block_progress_timeout", 8.0);
    monitor_.progress_distance = positiveParameter("motion_block_progress_distance", 0.10);
    escalation_delay_ = positiveParameter("motion_block_escalation_delay", 2.0);
    clear_enabled_ = declare_parameter<bool>("motion_block_clear_enabled", false);
    abort_enabled_ = declare_parameter<bool>("motion_block_abort_enabled", false);
    const bool publish_crop = declare_parameter<bool>("publish_cloud_crop", false);
    GridMapParameters grid;
    grid.resolution = positiveParameter("map_resolution", 0.08);
    grid.robot_radius = positiveParameter("inflation_radius", 0.22);
    const double vehicle_length = positiveParameter("vehicle_length", 1.0);
    const double vehicle_width = positiveParameter("vehicle_width", 0.47);
    const double padding = declare_parameter<double>("footprint_padding", 0.0);
    if (!std::isfinite(padding) || padding < 0.0)
      throw std::invalid_argument("footprint_padding must be finite and non-negative");
    footprint_length_ = vehicle_length + 2.0 * padding;
    footprint_width_ = vehicle_width + 2.0 * padding;
    // Every obstacle in the configured height crop occupies the ground column.
    grid.robot_min_height = 0.0;
    grid.robot_max_height = 0.0;
    grid.min_bound = {-terrain_filter_.radius, -terrain_filter_.radius, -grid.resolution / 2};
    grid.max_bound = {terrain_filter_.radius, terrain_filter_.radius, grid.resolution / 2};
    // Keep a voxel boundary just behind the rear bumper so a point grazing
    // that edge is less likely to occupy a voxel inside the starting footprint.
    const double rear_edge = -footprint_length_ / 2.0 - 0.1 * grid.resolution;
    grid.min_bound.x() = rear_edge -
        std::ceil((rear_edge + terrain_filter_.radius) / grid.resolution) * grid.resolution;
    usable_radius_ = terrain_filter_.radius - 0.5 * std::hypot(footprint_length_, footprint_width_) -
        std::sqrt(2.0) * grid.resolution;
    if (world_frame_.empty() || body_frame_.empty() || world_frame_ == body_frame_ ||
        !std::isfinite(terrain_filter_.min_height) || !std::isfinite(terrain_filter_.max_height) ||
        terrain_filter_.min_height >= terrain_filter_.max_height ||
        !std::isfinite(terrain_filter_.obstacle_height_thresh) ||
        terrain_filter_.obstacle_height_thresh < 0.0 || terrain_filter_.obstacle_height_thresh > 1.0 ||
        horizon_ >= usable_radius_)
      throw std::invalid_argument("Invalid planning frames, terrain crop or planning window");

    if (!std::isfinite(terrain_filter_.cost_traversity_thresh) ||
        terrain_filter_.cost_traversity_thresh < terrain_filter_.obstacle_height_thresh ||
        terrain_filter_.cost_traversity_thresh > 1.0)
      throw std::invalid_argument("cost_traversity_thresh must be between obstacle_height_thresh and 1.0");
    traversability_cost_weight_ = declare_parameter<double>("traversability_cost_weight", 0.5);
    if (!std::isfinite(traversability_cost_weight_) || traversability_cost_weight_ < 0.0)
      throw std::invalid_argument("traversability_cost_weight must be finite and non-negative");

    PlanParameters plan;
    plan.traversability_cost_weight = traversability_cost_weight_;
    plan.footprint_length = footprint_length_;
    plan.footprint_width = footprint_width_;
    plan.footprint_clearance = 0.08;
    plan.max_velocity = positiveParameter("max_velocity", 1.0);
    plan.max_acceleration = positiveParameter("max_acceleration", 2.0);
    plan.control_point_spacing = positiveParameter("control_point_spacing", 0.25);
    const int iterations = declare_parameter<int>("optimization_iterations", 40);
    if (iterations <= 0)
      throw std::invalid_argument("optimization_iterations must be positive");
    plan.optimization_iterations = iterations;
    map_ = std::make_shared<LocalGridMap>(grid);
    planner_ = std::make_unique<PlannerManager>(map_, plan);

    const auto sensor = rclcpp::SensorDataQoS().keep_last(1);
    odom_sub_ = create_subscription<Odom>("/odometry_horizon", sensor,
        [this](const Odom &message) { observeOdometry(message); });
    terrain_sub_ = create_subscription<Cloud>("/terrain_map", sensor,
        [this](Cloud::ConstSharedPtr message) {
          pending_cloud_ = std::move(message);
          cloud_received_ = Clock::now();
          if (!odometry_.empty() && stampOf(pending_cloud_->header) <= odometry_.back().stamp)
            maybeTriggerEventReplan();
        });
    plan_sub_ = create_subscription<Path>("/plan", 5,
        [this](Path::ConstSharedPtr message) {
          if (!quiesced_)
            global_path_ = std::move(message);
        });
    event_plan_sub_ = create_subscription<Path>("/multi_map_nav/event_plan", 5,
        [this](Path::ConstSharedPtr message) { event_path_.observePath(std::move(message)); });
    lease_sub_ = create_subscription<Status>("/multi_map_nav/event_path_lease", 5,
        [this](const Status &message) {
          event_path_.observeLease(message, Clock::now(), config_.task_id, config_.segment_id,
                                  event_session_);
        });

    path_pub_ = create_publisher<Path>("/local_path", 5);
    turn_preview_pub_ = create_publisher<Header>("/local_planner/turn_path_preview", 5);
    goal_pub_ = create_publisher<Point>("/local_goal", rclcpp::SensorDataQoS());
    body_goal_pub_ = create_publisher<Point>("/local_goal_body", rclcpp::SensorDataQoS());
    if (publish_crop)
      crop_pub_ = create_publisher<Cloud>("/planner_cloud_crop", rclcpp::SensorDataQoS());
    createContractInterfaces(guard_topic);
    timer_ = create_wall_timer(period, [this] {
      if (!last_replan_time_ ||
          Clock::now() - *last_replan_time_ >= std::chrono::duration<double>(replan_period_))
        replan();
    });
  }

private:
  double positiveParameter(const std::string &name, double default_value)
  {
    const double value = declare_parameter<double>(name, default_value);
    if (!std::isfinite(value) || value <= 0)
      throw std::invalid_argument(name + " must be finite and positive");
    return value;
  }

  double nonnegativeParameter(const std::string &name, double default_value)
  {
    const double value = declare_parameter<double>(name, default_value);
    if (!std::isfinite(value) || value < 0)
      throw std::invalid_argument(name + " must be finite and non-negative");
    return value;
  }

  void createContractInterfaces(const std::string &guard_topic)
  {
    const auto latched = rclcpp::QoS(1).reliable().transient_local();
    goal_state_pub_ = create_publisher<String>("/local_planner/goal_state", latched);
    nav_state_pub_ = create_publisher<UInt8>("/local_planner/navigation_state", latched);
    motion_block_pub_ = create_publisher<Status>("/local_planner/motion_block_state", 10);
    replan_pub_ = create_publisher<Status>("/local_planner/replan_request", 10);
    blockage_cloud_pub_ = create_publisher<Cloud>("/local_planner/global_blockage", 5);
    obstacle_pub_ = create_publisher<String>("/navigation/obstacle_policy_state", latched);
    publishNavigationState();
    mode_command::publish(obstacle_pub_, "policy", "avoid");

    health_sub_ = create_subscription<Health>("/localization_health", 1,
        [this](const Health &message) { observeHealth(message); });
    reset_sub_ = create_subscription<Header>("/localization_reset", latched,
        [this](const Header &message) {
          resetEnvironment(std::max(now().nanoseconds(), stampOf(message)));
          odometry_.clear();
        });
    guard_sub_ = create_subscription<Bool>(guard_topic, 1, [this](const Bool &message) {
      const double tick = seconds(Clock::now());
      guard_.observe(message.data == guard_requests_stop_, tick);
      if (guard_.shouldStop(tick))
      {
        resetBlockage();
        publishStop("guard_stop");
      }
    });
    gait_sub_ = create_subscription<Gait>("/robot_gait_state", 1, [this](const Gait &message) {
      if (gait_ != message.data)
        resetBlockage();
      gait_ = message.data;
    });

    configure_srv_ = create_service<Configure>("/local_planner/configure",
        [this](Configure::Request::ConstSharedPtr request, Configure::Response::SharedPtr response) {
          configure(*request, *response);
        });
    obstacle_srv_ = create_service<ObstaclePolicy>("/navigation/set_obstacle_policy",
        [this](ObstaclePolicy::Request::ConstSharedPtr request, ObstaclePolicy::Response::SharedPtr response) {
          std::string policy, id;
          auto &result = response->result;
          if (!mode_command::parse(request->parameters, "policy", {"avoid", "stop"},
                                   policy, id, result.reason))
            return;
          if (state_ == NavigationState::RUNNING)
          {
            result.reason = "quiesce navigation before changing obstacle policy";
            return;
          }
          obstacle_policy_ = policy == "avoid" ? Configure::Request::OBSTACLE_AVOID :
                                                Configure::Request::OBSTACLE_STOP;
          resetBlockage();
          mode_command::publish(obstacle_pub_, "policy", policy, id);
          result.successful = true;
          result.reason = "obstacle policy applied";
        });
    event_config_srv_ = create_service<EventConfig>("/local_planner/enable_event_replanning",
        [this](EventConfig::Request::ConstSharedPtr request, EventConfig::Response::SharedPtr response) {
          auto &result = response->results.emplace_back();
          try
          {
            configureEvent(*request);
            result.successful = true;
          }
          catch (const std::exception &error)
          {
            result.reason = error.what();
          }
        });
    clear_client_ = create_client<ClearLocal>("/clear_local");
    abort_client_ = create_client<NavigationTask>("/multi_map_nav/abort_navigation");
    quiesce_srv_ = create_service<NavigationTask>("/local_planner/quiesce",
        [this](NavigationTask::Request::ConstSharedPtr request, NavigationTask::Response::SharedPtr response) {
          handoff(request->task_id, false, *response);
        });
    finish_srv_ = create_service<NavigationTask>("/local_planner/finish",
        [this](NavigationTask::Request::ConstSharedPtr request, NavigationTask::Response::SharedPtr response) {
          handoff(request->task_id, true, *response);
        });
  }

  void configure(const Configure::Request &request, Configure::Response &response)
  {
    if (request.arrival_mode != "precise" && request.arrival_mode != "coarse" &&
        request.arrival_mode != "position_only")
      response.message = "invalid arrival_mode";
    else if (!std::isfinite(request.terminal_xy_tolerance) || request.terminal_xy_tolerance < 0 ||
             !std::isfinite(request.terminal_yaw_tolerance) || request.terminal_yaw_tolerance < 0 ||
             !std::isfinite(request.speed_limit_mps) || request.speed_limit_mps < 0 ||
             (!request.terminal_pose.header.frame_id.empty() && !worldFromBody(request.terminal_pose.pose)))
      response.message = "invalid segment tolerances, speed limit or terminal pose";
    else if (request.task_id < config_.task_id)
      response.message = "stale task_id";
    else if (request.task_id == config_.task_id && request.segment_id < config_.segment_id)
      response.message = "stale segment_id";
    else if (request.task_id != config_.task_id && !request.reset_task_state)
      response.message = "new task requires reset_task_state=true";
    else
    {
      const bool same_segment = configured_ && request.task_id == config_.task_id &&
                                request.segment_id == config_.segment_id;
      if (same_segment && (request.arrival_mode != config_.arrival_mode ||
          request.terminal_xy_tolerance != config_.terminal_xy_tolerance ||
          request.terminal_yaw_tolerance != config_.terminal_yaw_tolerance ||
          request.speed_limit_mps != config_.speed_limit_mps ||
          request.terminal_pose.header.frame_id != config_.terminal_pose.header.frame_id ||
          request.terminal_pose.pose != config_.terminal_pose.pose))
      {
        response.message = "conflicting configuration for existing segment_id";
        return;
      }
      if (!same_segment)
        resetRoute(NavigationState::IDLE);
      config_ = request;
      configured_ = true;
      quiesced_ = false;
      response.success = true;
      response.message = "local navigation segment configured";
    }
  }

  void configureEvent(const EventConfig::Request &request)
  {
    std::map<std::string, rclcpp::Parameter> parameters;
    for (const auto &message : request.parameters)
      if (!parameters.emplace(message.name, rclcpp::Parameter::from_parameter_msg(message)).second)
        throw std::invalid_argument("duplicate event configuration field");
    const bool blockage = parameters.count("blockage_confirm_sec");
    const bool bounded = parameters.count("blockage_max_wait_sec");
    if (parameters.size() != (blockage ? (bounded ? 9u : 8u) : 6u) || (bounded && !blockage))
      throw std::invalid_argument("invalid event configuration fields");
    const auto task = parameters.at("task_id").as_int();
    const auto segment = parameters.at("segment_id").as_int();
    const auto session = parameters.at("session_id").as_string();
    const double timeout = parameters.at("wait_timeout").as_double();
    const double deviation = parameters.at("deviation_distance").as_double();
    const double confirm = parameters.at("deviation_confirm_time").as_double();
    if (!configured_ || quiesced_ || state_ != NavigationState::IDLE ||
        task <= 0 || segment <= 0 || static_cast<std::uint64_t>(task) != config_.task_id ||
        static_cast<std::uint64_t>(segment) != config_.segment_id || session.empty())
      throw std::invalid_argument("stale, inactive or already running segment");
    for (const double value : {timeout, deviation, confirm})
      if (!std::isfinite(value) || value <= 0.0)
        throw std::invalid_argument("invalid event configuration threshold");

    double blockage_confirm = 0.0;
    double blockage_max_wait = 0.0;
    bool periodic = false;
    if (blockage)
    {
      blockage_confirm = parameters.at("blockage_confirm_sec").as_double();
      blockage_max_wait = bounded ? parameters.at("blockage_max_wait_sec").as_double() :
          std::max(60.0, blockage_confirm + 10.0);
      periodic = parameters.at("periodic").as_bool();
      if (!std::isfinite(blockage_confirm) || blockage_confirm <= 0.0 ||
          !std::isfinite(blockage_max_wait) || blockage_max_wait <= blockage_confirm)
        throw std::invalid_argument("invalid blockage confirmation budget");
    }

    event_path_ = {};
    event_session_ = session;
    event_timeout_ = timeout;
    event_deviation_distance_ = deviation;
    event_deviation_confirm_ = confirm;
    event_blockage_confirm_ = blockage_confirm;
    event_blockage_max_wait_ = blockage_max_wait;
    event_periodic_ = periodic;
    event_wait_since_ = Clock::now();
    event_wait_revision_.reset();
    event_wait_block_ = MotionBlock::NONE;
    event_blockage_cloud_.reset();
    event_recovery_origin_.reset();
    event_deviation_since_.reset();
  }

  void handoff(std::uint64_t task, bool finish, NavigationTask::Response &response)
  {
    if (task < config_.task_id)
    {
      response.success = true;
      response.message = "old task no longer owns local planner";
      return;
    }
    if (finish && (task != config_.task_id || quiesced_))
    {
      response.message = "normal completion is stale or superseded by stop/preemption";
      return;
    }
    quiesced_ = true;
    resetRoute(finish ? NavigationState::SUCCEEDED : NavigationState::FAILED);
    response.success = true;
    response.message = "local planner stopped";
  }

  void publishNavigationState()
  {
    UInt8 message;
    message.data = state_ == NavigationState::IDLE ? 0 : state_ == NavigationState::RUNNING ? 1 : 2;
    nav_state_pub_->publish(message);
  }

  void setState(NavigationState state)
  {
    if (state != state_)
    {
      state_ = state;
      publishNavigationState();
    }
  }

  bool navigationActive(Clock::time_point tick) const
  {
    return !quiesced_ && (state_ == NavigationState::RUNNING ||
        (state_ == NavigationState::IDLE &&
         ((global_path_ && !global_path_->poses.empty()) ||
          (eventOwned() && event_path_.usable(tick, lease_timeout_)))));
  }

  void warnEmptyPath(const char *reason)
  {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "Empty /local_path: %s", reason);
  }

  void publishStop(const char *reason = nullptr)
  {
    if (reason && navigationActive(Clock::now()))
      warnEmptyPath(reason);
    committed_path_.reset();
    Path stopped;
    stopped.header.stamp = now();
    stopped.header.frame_id = body_frame_;
    path_pub_->publish(stopped);
  }

  void resetBlockage()
  {
    monitor_.reset();
    blocked_since_.reset();
    observed_blockage_since_.reset();
    blockage_wait_since_.reset();
    blockage_passable_since_.reset();
  }

  void resetRoute(NavigationState state)
  {
    global_path_.reset();
    event_path_ = {};
    event_session_.clear();
    event_blockage_confirm_ = 0.0;
    event_blockage_max_wait_ = 0.0;
    event_periodic_ = false;
    event_wait_since_.reset();
    event_wait_revision_.reset();
    event_wait_block_ = MotionBlock::NONE;
    event_blockage_cloud_.reset();
    event_recovery_origin_.reset();
    event_deviation_since_.reset();
    adapted_path_.reset();
    last_lateral_side_ = 0;
    last_lateral_side_time_.reset();
    global_reference_ = {};
    event_reference_ = {};
    planner_->resetTrajectories();
    resetBlockage();
    failed_at_.reset();
    clear_requested_ = abort_requested_ = false;
    setState(state);
    publishStop();
  }

  void resetEnvironment(std::int64_t stamp, const char *reason = "localization_reset")
  {
    terrain_reset_stamp_ = stamp;
    pending_cloud_.reset();
    terrain_.reset();
    previous_observation_.reset();
    map_->reset();
    planner_->resetTrajectories();
    last_lateral_side_ = 0;
    last_lateral_side_time_.reset();
    event_deviation_since_.reset();
    resetBlockage();
    publishStop(reason);
  }

  bool localizationAllowed(std::int64_t stamp, Clock::time_point tick) const
  {
    if (!health_received_)
      return !require_health_ && !health_invalid_;
    return !health_invalid_ && (health_.report.mode == 1 || health_.report.mode == 2) &&
        (!require_health_ || (fresh(*health_received_, tick, health_timeout_) &&
         stamp * 1e-9 - health_.report.stamp <= health_timeout_ &&
         stamp * 1e-9 - health_.report.stamp >= -0.05));
  }

  void observeHealth(const Health &message)
  {
    const auto stamp = now().nanoseconds();
    const auto tick = Clock::now();
    const bool was_allowed = localizationAllowed(stamp, tick);
    const auto receipt = health_.observe(message, stamp * 1e-9, health_timeout_);
    if (receipt == HealthReceipt::IGNORED)
      return;
    health_invalid_ = receipt == HealthReceipt::INVALID;
    if (health_invalid_)
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "Invalid localization health: %s",
                           health_.error.c_str());
    else
      health_received_ = tick;

    const bool allowed = localizationAllowed(stamp, tick);
    if (health_.restarted || !allowed || !was_allowed)
      resetEnvironment(stamp, allowed ? "localization_reset" : "localization_unhealthy");
    localization_blocked_ = !allowed;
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
      previous_observation_.reset();
    }
    if (!odometry_.empty() && stamp <= odometry_.back().stamp)
      return;

    const auto &twist = message.twist.twist;
    odometry_.push_back({stamp, Clock::now(), *transform, world_frame, message.child_frame_id,
                         {twist.linear.x, twist.linear.y, twist.linear.z},
                         {twist.angular.x, twist.angular.y, twist.angular.z}});
    while (odometry_.size() > 1 &&
           (odometry_.size() > 512 || (stamp - odometry_.front().stamp) * 1e-9 > odom_timeout_))
      odometry_.pop_front();
    if (pending_cloud_ && stampOf(pending_cloud_->header) <= stamp)
      maybeTriggerEventReplan();
  }

  void updateTerrain(const OdometrySample &odom, std::int64_t now_stamp, Clock::time_point tick)
  {
    if (!pending_cloud_)
      return;
    const auto cloud = std::exchange(pending_cloud_, {});
    const auto stamp = stampOf(cloud->header);
    if (stamp <= terrain_reset_stamp_ || !fresh(stamp, now_stamp, terrain_timeout_) ||
        !fresh(cloud_received_, tick, terrain_timeout_) ||
        (terrain_ && stamp <= terrain_->stamp))
      return;

    const bool in_world = cloud->header.frame_id == odom.world_frame;
    if (!in_world && (cloud->header.frame_id.empty() ||
        (cloud->header.frame_id != body_frame_ && cloud->header.frame_id != odom.child_frame)))
    {
      terrain_.reset();
      return;
    }
    Eigen::Isometry3d world_from_body_at_cloud = odom.world_from_body;
    if (!in_world || dynamic_obstacle_margin_ > 0.0)
    {
      const auto after = std::lower_bound(odometry_.begin(), odometry_.end(), stamp,
          [](const OdometrySample &sample, std::int64_t time) { return sample.stamp < time; });
      if (after == odometry_.begin() || after == odometry_.end())
      {
        const auto &nearest = after == odometry_.end() ? odometry_.back() : *after;
        if (!in_world && std::abs(stamp - nearest.stamp) * 1e-9 > odom_timeout_)
        {
          terrain_.reset();
          return;
        }
        world_from_body_at_cloud = nearest.world_from_body;
      }
      else
      {
        const auto &before = *std::prev(after);
        const double fraction = static_cast<double>(stamp - before.stamp) / (after->stamp - before.stamp);
        const Eigen::Quaterniond from(before.world_from_body.linear());
        const Eigen::Quaterniond to(after->world_from_body.linear());
        world_from_body_at_cloud.linear() = from.slerp(fraction, to).toRotationMatrix();
        world_from_body_at_cloud.translation() = (1 - fraction) * before.world_from_body.translation() +
            fraction * after->world_from_body.translation();
      }
    }
    auto points = readTerrain(*cloud);
    if (!points)
    {
      terrain_.reset();
      return;
    }
    const Eigen::Isometry3d world_from_cloud = in_world ? Eigen::Isometry3d::Identity() :
        world_from_body_at_cloud;
    previous_observation_ = terrain_ ? std::move(terrain_->observation) : std::nullopt;
    terrain_ = TerrainSample{stamp, cloud_received_, std::move(*points), world_from_cloud,
                             cloud->header.frame_id, odom.world_frame, std::nullopt};
    if (dynamic_obstacle_margin_ > 0.0)
    {
      const auto world_from_level = worldFromLevelBody(world_from_body_at_cloud);
      auto &observation = terrain_->observation.emplace();
      observation.stamp = stamp;
      observation.origin = world_from_level.translation();
      const Eigen::Isometry3d level_from_cloud = world_from_level.inverse() * world_from_cloud;
      for (const auto &point : terrain_->points)
      {
        const Vec3 local = level_from_cloud * point.position;
        observation.max_range = std::max(observation.max_range, local.norm());
      }
      observation.max_range = std::min(observation.max_range, terrain_filter_.radius);
      const auto obstacles = cropObstacles(terrain_->points, level_from_cloud, terrain_filter_);
      observation.obstacle_cells.reserve(obstacles.size());
      for (const auto &obstacle : obstacles)
      {
        const Vec3 world = world_from_level * obstacle.position;
        observation.obstacle_cells.insert(xyCell(world.x(), world.y(), obstacle_cell_size));
      }
    }
  }

  std::vector<Vec3> addDynamicObstacleMargin(const std::vector<TerrainPoint> &obstacles,
                                             const Eigen::Isometry3d &world_from_planning) const
  {
    if (!previous_observation_ || !terrain_->observation)
      return {};
    const auto &previous = *previous_observation_;
    const double age = (terrain_->stamp - previous.stamp) * 1e-9;
    const double observed_range = previous.max_range - 0.5;
    if (age <= 0.0 || age > dynamic_obstacle_max_age_ || observed_range <= 0.0)
      return {};

    const double resolution = map_->getResolution();
    const double radius = std::min(dynamic_obstacle_margin_, 2.0 * terrain_filter_.radius);
    const int cells = static_cast<int>(radius / resolution);
    std::vector<Eigen::Vector2d> offsets;
    for (int dx = -cells; dx <= cells; ++dx)
      for (int dy = -cells; dy <= cells; ++dy)
      {
        const Eigen::Vector2d offset(dx * resolution, dy * resolution);
        if ((dx != 0 || dy != 0) && offset.squaredNorm() <= radius * radius)
          offsets.push_back(offset);
      }

    std::vector<Vec3> occupied;
    std::unordered_set<XYCell, XYCellHash> expanded_cells;
    for (const auto &obstacle : obstacles)
    {
      const Vec3 world = world_from_planning * obstacle.position;
      if ((world - previous.origin).squaredNorm() >= observed_range * observed_range)
        continue;
      const auto cell = xyCell(world.x(), world.y(), obstacle_cell_size);
      if (!expanded_cells.insert(cell).second)
        continue;
      const auto [x, y] = cell;
      bool seen = false;
      for (int dx = -1; dx <= 1 && !seen; ++dx)
        for (int dy = -1; dy <= 1 && !seen; ++dy)
          seen = previous.obstacle_cells.count({x + dx, y + dy}) != 0;
      if (seen)
        continue;

      for (const auto &offset : offsets)
      {
        const Eigen::Vector2d extra = obstacle.position.head<2>() + offset;
        if (std::abs(extra.x()) > footprint_length_ / 2.0 + 0.05 ||
            std::abs(extra.y()) > footprint_width_ / 2.0 + 0.05)
          occupied.emplace_back(extra.x(), extra.y(), 0.0);
      }
    }
    return occupied;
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

  bool eventOwned() const
  {
    return !configured_ || event_path_.ownedBy(config_.task_id, config_.segment_id);
  }

  std::optional<BlockageObservation> routeBlockage(
      const std::vector<TerrainPoint> &obstacles, const std::vector<Vec3> &corridor,
      const Eigen::Isometry3d &planning_from_world) const
  {
    const double start_clearance = std::hypot(footprint_length_, footprint_width_) / 2.0;
    for (std::size_t i = 1; i < corridor.size(); ++i)
    {
      const auto start = (planning_from_world * corridor[i - 1]).head<2>().eval();
      const Eigen::Vector2d delta = (planning_from_world * corridor[i]).head<2>() - start;
      const double length = delta.norm();
      if (length < 1e-6)
        continue;
      const Eigen::Vector2d direction = delta / length;
      const Eigen::Vector2d normal(-direction.y(), direction.x());
      std::vector<const TerrainPoint *> hits;
      const TerrainPoint *nearest = nullptr;
      double station = length + footprint_length_;
      for (const auto &obstacle : obstacles)
      {
        const auto xy = obstacle.position.head<2>();
        const Eigen::Vector2d offset = xy - start;
        const double along = direction.dot(offset);
        if (obstacle.intensity < 0.0 || xy.norm() <= start_clearance || direction.dot(xy) <= 0.0 ||
            along < -footprint_length_ / 2.0 || along > length + footprint_length_ / 2.0 ||
            std::abs(offset.dot(normal)) > footprint_width_ / 2.0)
          continue;
        hits.push_back(&obstacle);
        if (along < station)
        {
          station = along;
          nearest = &obstacle;
        }
      }
      if (!nearest)
        continue;

      BlockageObservation observation{{}, {direction.x(), direction.y(), 0.0}};
      // The global layer derives a transverse blockage from this station and
      // checks the reported points against its own recent terrain frames.
      for (const auto *hit : hits)
        if (direction.dot((hit->position - nearest->position).head<2>()) <=
            2.0 * map_->getResolution())
          observation.points.push_back(*hit);
      return observation;
    }
    return std::nullopt;
  }

  Cloud blockageCloud(const BlockageObservation &observation,
                      const Eigen::Isometry3d &world_from_planning) const
  {
    Cloud cloud;
    cloud.header.frame_id = terrain_->cloud_frame;
    cloud.header.stamp = rclcpp::Time(terrain_->stamp);
    const Eigen::Isometry3d cloud_from_planning = terrain_->world_from_cloud.inverse() *
        world_from_planning;
    const Vec3 direction = cloud_from_planning.linear() * observation.direction;
    const auto yaw_in_cloud = static_cast<float>(std::atan2(direction.y(), direction.x()));
    sensor_msgs::PointCloud2Modifier modifier(cloud);
    modifier.setPointCloud2Fields(5,
        "x", 1, sensor_msgs::msg::PointField::FLOAT32,
        "y", 1, sensor_msgs::msg::PointField::FLOAT32,
        "z", 1, sensor_msgs::msg::PointField::FLOAT32,
        "intensity", 1, sensor_msgs::msg::PointField::FLOAT32,
        "blockage_path_yaw", 1, sensor_msgs::msg::PointField::FLOAT32);
    modifier.resize(observation.points.size());
    cloud.is_dense = true;
    sensor_msgs::PointCloud2Iterator<float> x(cloud, "x"), y(cloud, "y"), z(cloud, "z"),
        intensity(cloud, "intensity"), yaw(cloud, "blockage_path_yaw");
    for (const auto &sample : observation.points)
    {
      const Vec3 point = cloud_from_planning * sample.position;
      *x = point.x();
      *y = point.y();
      *z = point.z();
      *intensity = sample.intensity;
      *yaw = yaw_in_cloud;
      ++x;
      ++y;
      ++z;
      ++intensity;
      ++yaw;
    }
    return cloud;
  }

  void publishReplan(const std::string &reason)
  {
    std::int64_t observation_stamp = 0;
    if (reason == "blocked" && event_blockage_cloud_)
    {
      observation_stamp = stampOf(event_blockage_cloud_->header);
      if (observation_stamp <= terrain_reset_stamp_)
        return;
      blockage_cloud_pub_->publish(*event_blockage_cloud_);
    }
    Status message;
    message.name = "local_planner_replanning";
    message.message = reason;
    message.values.emplace_back().set__key("task_id").set__value(std::to_string(config_.task_id));
    message.values.emplace_back().set__key("segment_id").set__value(std::to_string(config_.segment_id));
    message.values.emplace_back().set__key("revision").set__value(
        std::to_string(eventOwned() ? event_path_.revision() : 0));
    message.values.emplace_back().set__key("session_id").set__value(
        eventOwned() ? event_path_.session() : event_session_);
    message.values.emplace_back().set__key("observation_stamp_ns").set__value(
        std::to_string(observation_stamp));
    replan_pub_->publish(message);
  }

  void waitForEventReplan(Clock::time_point tick, const std::string &reason)
  {
    if (event_session_.empty())
      return;
    event_wait_reason_ = reason;
    event_wait_block_ = reason == "blocked" ? block_reason_ : MotionBlock::NONE;
    event_wait_revision_ = event_path_.revision();
    event_wait_since_ = tick;
    next_event_request_ = tick + std::chrono::milliseconds(200);
  }

  void publishBlockage(MotionBlock block)
  {
    Status message;
    message.name = "local_planner/motion_block_state";
    message.level = Status::WARN;
    message.message = block == MotionBlock::NO_PATH ? "no_path" : "low_motion";
    message.values.emplace_back().set__key("task_id").set__value(std::to_string(config_.task_id));
    message.values.emplace_back().set__key("segment_id").set__value(std::to_string(config_.segment_id));
    motion_block_pub_->publish(message);
  }

  void observeConfirmedBlockage(Clock::time_point tick, const OdometrySample &odom, bool found,
                               MotionBlock block, const std::vector<TerrainPoint> *obstacles,
                               const std::vector<Vec3> *corridor,
                               const Eigen::Isometry3d *world_from_planning)
  {
    const double time = seconds(tick);
    const Eigen::Vector2d position = odom.world_from_body.translation().head<2>();
    if (found && block == MotionBlock::NONE)
    {
      observed_blockage_since_.reset();
      if (!blockage_passable_since_)
        blockage_passable_since_ = time;
      if (time - *blockage_passable_since_ >= 1.0)
        blockage_wait_since_.reset();
      return;
    }
    blockage_passable_since_.reset();
    if (!blockage_wait_since_)
      blockage_wait_since_ = time;
    if (time - *blockage_wait_since_ >= event_blockage_max_wait_)
    {
      if (block == MotionBlock::NONE)
      {
        publishBlockage(MotionBlock::NO_PATH);
        block = MotionBlock::NO_PATH;
      }
      failNavigation(tick, block);
      return;
    }

    const auto observation = obstacles && corridor && world_from_planning && terrain_ &&
        terrain_->cloud_frame == odom.child_frame ?
        routeBlockage(*obstacles, *corridor, world_from_planning->inverse()) : std::nullopt;
    if (!observation)
    {
      observed_blockage_since_.reset();
      return;
    }

    if (!observed_blockage_since_ || (position - observed_blockage_origin_).norm() >= 0.75)
    {
      observed_blockage_since_ = time;
      observed_blockage_origin_ = position;
      observed_blockage_initial_stamp_ = terrain_->stamp;
    }
    if (block != MotionBlock::NONE && terrain_->stamp > observed_blockage_initial_stamp_ &&
        time - *observed_blockage_since_ >= event_blockage_confirm_)
    {
      event_blockage_cloud_ = blockageCloud(*observation, *world_from_planning);
      if (!event_recovery_origin_)
        event_recovery_origin_ = position;
      publishReplan("blocked");
      waitForEventReplan(tick, "blocked");
    }
  }

  void observeMotion(Clock::time_point tick, const OdometrySample &odom, bool found,
                     const std::vector<TerrainPoint> *obstacles = nullptr,
                     const std::vector<Vec3> *corridor = nullptr,
                     const Eigen::Isometry3d *world_from_planning = nullptr)
  {
    if (!monitor_enabled_ || !configured_ || config_.task_id == 0)
      return;
    const double time = seconds(tick);
    const auto &position = odom.world_from_body.translation();
    if (found && event_recovery_origin_ &&
        (position.head<2>() - *event_recovery_origin_).norm() >= 0.25)
    {
      publishReplan("progress");
      event_recovery_origin_.reset();
    }
    const auto block = monitor_.observe(time, position.x(), position.y(), found);
    if (block == MotionBlock::NONE)
      blocked_since_.reset();
    const bool newly_blocked = block != MotionBlock::NONE &&
        (!blocked_since_ || block != block_reason_);
    if (newly_blocked)
    {
      blocked_since_ = time;
      block_reason_ = block;
      if (block == MotionBlock::NO_PATH)
        publishBlockage(block);
    }
    if (!event_session_.empty() && event_blockage_confirm_ > 0.0)
    {
      observeConfirmedBlockage(tick, odom, found, block, obstacles, corridor, world_from_planning);
      return;
    }
    if (block == MotionBlock::NONE)
      return;
    if (newly_blocked)
    {
      if (!event_session_.empty() && !event_recovery_origin_)
        event_recovery_origin_ = position.head<2>();
      publishReplan("blocked");
      waitForEventReplan(tick, "blocked");
    }
    if (time - *blocked_since_ >= escalation_delay_)
      failNavigation(tick, block);
  }

  void failNavigation(Clock::time_point tick, MotionBlock reason)
  {
    failed_at_ = tick;
    block_reason_ = reason;
    setState(NavigationState::FAILED);
    if (reason == MotionBlock::LOW_MOTION)
      next_motion_report_ = tick;
  }

  void requestRecovery(Clock::time_point tick)
  {
    if (!failed_at_)
      return;
    if (block_reason_ == MotionBlock::LOW_MOTION && tick >= next_motion_report_)
    {
      publishBlockage(block_reason_);
      next_motion_report_ = tick + std::chrono::seconds(1);
    }
    // Bound pending requests if a server disappears before answering.
    clear_client_->prune_requests_older_than(std::chrono::system_clock::now() - std::chrono::seconds(5));
    abort_client_->prune_requests_older_than(std::chrono::system_clock::now() - std::chrono::seconds(5));
    if (clear_enabled_ && !clear_requested_ && clear_client_->service_is_ready())
    {
      auto request = std::make_shared<ClearLocal::Request>();
      request->data = true;
      clear_client_->async_send_request(request);
      clear_requested_ = true;
    }
    if (abort_enabled_ && config_.task_id != 0 && !abort_requested_ &&
        tick - *failed_at_ >= std::chrono::seconds(1) && abort_client_->service_is_ready())
    {
      auto request = std::make_shared<NavigationTask::Request>();
      request->task_id = config_.task_id;
      abort_client_->async_send_request(request);
      abort_requested_ = true;
    }
  }

  bool isFootprintSegmentFree(const Eigen::Vector2d &start, const Eigen::Vector2d &delta,
                              double yaw) const
  {
    const double step = std::min(map_->getResolution() * 0.5, 0.1);
    const auto steps = static_cast<std::size_t>(std::max(1.0, std::ceil(delta.norm() / step)));
    for (std::size_t i = 0; i <= steps; ++i)
    {
      const Eigen::Vector2d center = start + (static_cast<double>(i) / steps) * delta;
      if (!map_->isFootprintFree(center, yaw, footprint_length_, footprint_width_))
        return false;
    }
    return true;
  }

  bool isSampledPathFree(const Path &candidate) const
  {
    Eigen::Vector2d last = Eigen::Vector2d::Zero();
    bool entering = true;
    for (const auto &pose : candidate.poses)
    {
      const Vec3 point = positionOf(pose.pose.position);
      if (!point.allFinite() || point.norm() >= usable_radius_)
        return false;

      // Downstream consumers join samples with straight segments.
      const Eigen::Vector2d delta = point.head<2>() - last;
      const auto &orientation = pose.pose.orientation;
      const bool moving = delta.squaredNorm() > 1e-16;
      const double yaw = moving ? std::atan2(delta.y(), delta.x()) :
          2.0 * std::atan2(orientation.z, orientation.w);
      if (!isFootprintSegmentFree(last, delta, yaw))
        return false;
      // The follower may translate, including in reverse, before it aligns with the path.
      if (entering && moving)
      {
        if (!isFootprintSegmentFree(last, delta, 0.0))
          return false;
        entering = false;
      }
      last = point.head<2>();
    }
    return candidate.poses.size() > 1;
  }

  Path planProgressFallback(const Header &header, const Vec3 &goal, double preferred_sign,
                            Clock::time_point deadline)
  {
    Path best;
    best.header = header;
    double best_score = -std::numeric_limits<double>::infinity();
    double best_dist = 0.0, best_angle_deg = 0.0, best_progress = 0.0;
    const double goal_dist = goal.head<2>().norm();
    const double goal_angle = std::atan2(goal.y(), goal.x());
    const double radians_per_degree = std::acos(-1.0) / 180.0;
    for (const double dist : {2.2, 1.6, 1.1, 0.7})
    {
      if (dist >= usable_radius_ || dist > horizon_ || Clock::now() >= deadline)
        continue;
      const double segments = std::ceil(dist / path_spacing_);
      if (segments > 100000)
        continue;
      const auto steps = static_cast<std::size_t>(segments);
      for (const int angle_deg : {0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75,
                                  90, -90, 110, -110, 130, -130})
      {
        if (Clock::now() >= deadline)
          break;
        const double angle = angle_deg * radians_per_degree;
        const Vec3 end(dist * std::cos(angle), dist * std::sin(angle), 0.0);
        const double progress = goal_dist - (goal - end).head<2>().norm();
        if (progress <= 0.15)
          continue;
        const double heading_error = angle - goal_angle;
        const double side_bonus = preferred_sign * std::sin(heading_error) > 0.0 ? 0.15 : 0.0;
        const double score = progress + 0.20 * std::cos(heading_error) + side_bonus + 0.08 * dist;
        if (score <= best_score || map_->getInflateOccupancy(end) != 0)
          continue;

        Path candidate;
        candidate.header = header;
        candidate.poses.reserve(steps + 1);
        const double yaw_z = std::sin(angle / 2.0);
        const double yaw_w = std::cos(angle / 2.0);
        for (std::size_t i = 0; i <= steps; ++i)
        {
          const Vec3 point = (static_cast<double>(i) / steps) * end;
          auto &pose = candidate.poses.emplace_back();
          pose.header = header;
          pose.pose.position = makePoint(header, point).point;
          pose.pose.orientation.z = yaw_z;
          pose.pose.orientation.w = yaw_w;
        }
        if (!isSampledPathFree(candidate))
          continue;
        best = std::move(candidate);
        best_score = score;
        best_dist = dist;
        best_angle_deg = angle_deg;
        best_progress = progress;
      }
    }
    if (!best.poses.empty())
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                           "Progress fallback path dist=%.2f m angle=%.1f deg progress=%.2f m",
                           best_dist, best_angle_deg, best_progress);
    return best;
  }

  Path planTopologicalFallback(const Header &header, const Vec3 &goal, Clock::time_point deadline)
  {
    Path candidate;
    candidate.header = header;
    const auto path = planner_->searchGridPath(
        Vec3::Zero(), goal, deadline, std::numeric_limits<double>::infinity());
    if (path.size() < 2)
      return candidate;

    std::vector<double> lengths(path.size(), 0.0);
    for (std::size_t i = 1; i < path.size(); ++i)
      lengths[i] = lengths[i - 1] + (path[i] - path[i - 1]).norm();

    const auto appendSegment = [&](const Vec3 &start, const Vec3 &end) {
      const Vec3 delta = end - start;
      const double length = delta.norm();
      if (length <= 1e-8)
        return;
      const auto steps = static_cast<std::size_t>(std::ceil(length / path_spacing_));
      const double yaw = std::atan2(delta.y(), delta.x());
      for (std::size_t i = candidate.poses.empty() ? 0 : 1; i <= steps; ++i)
      {
        const Vec3 point = start + (static_cast<double>(i) / steps) * delta;
        auto &pose = candidate.poses.emplace_back();
        pose.header = header;
        pose.pose.position = makePoint(header, point).point;
        pose.pose.orientation.z = std::sin(yaw / 2.0);
        pose.pose.orientation.w = std::cos(yaw / 2.0);
      }
    };

    double previous_length = std::numeric_limits<double>::infinity();
    for (const double target_length : {1.5, 1.2, 0.9, 0.6})
    {
      if (Clock::now() >= deadline)
        break;
      const double length = std::min(target_length, lengths.back());
      if (length <= 1e-8 || length == previous_length || length / path_spacing_ > 100000)
        continue;
      previous_length = length;
      const auto edge = static_cast<std::size_t>(
          std::lower_bound(lengths.begin(), lengths.end(), length) - lengths.begin());
      const double fraction = (length - lengths[edge - 1]) / (lengths[edge] - lengths[edge - 1]);
      const Vec3 end = path[edge - 1] + fraction * (path[edge] - path[edge - 1]);

      appendSegment(path.front(), end);
      bool free = isSampledPathFree(candidate);
      double prefix_length = (end - path.front()).norm();
      if (!free && Clock::now() < deadline)
      {
        // Keep each grid corner when sampling the polyline.
        candidate.poses.clear();
        for (std::size_t i = 1; i < edge; ++i)
          appendSegment(path[i - 1], path[i]);
        appendSegment(path[edge - 1], end);
        free = isSampledPathFree(candidate);
        prefix_length = length;
      }
      if (free && Clock::now() < deadline)
      {
        const double angle = std::atan2(end.y(), end.x()) * 180.0 / std::acos(-1.0);
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                             "Topological fallback path prefix=%.2f m total=%.2f m angle=%.1f deg",
                             prefix_length, lengths.back(), angle);
        return candidate;
      }
      candidate.poses.clear();
    }
    return candidate;
  }

  Path remainingPath(const Header &header, const Eigen::Isometry3d &planning_from_world,
                     const Path::ConstSharedPtr &reference, bool leased, bool terminal) const
  {
    Path remaining;
    remaining.header = header;
    if (!committed_path_ || path_reuse_timeout_ == 0 ||
        !fresh(committed_path_->created, Clock::now(), path_reuse_timeout_) ||
        committed_path_->world_frame != adapted_frame_ || committed_path_->terminal != terminal)
      return remaining;
    const auto &previous = *committed_path_;
    if (leased ? (previous.event_session != event_path_.session() ||
                  stampOf(previous.reference->header) != stampOf(reference->header)) :
        (!previous.event_session.empty() ||
         (previous.reference != reference && *previous.reference != *reference)))
      return remaining;
    const Eigen::Isometry3d planning_from_previous = planning_from_world * previous.world_from_planning;
    std::vector<Vec3> points;
    points.reserve(previous.path.poses.size());
    for (const auto &pose : previous.path.poses)
    {
      auto point = Vec3(planning_from_previous * positionOf(pose.pose.position));
      point.z() = 0;
      points.push_back(point);
    }
    // Only project onto the start of the old path. This prevents a crossing
    // or a nearby later turn from skipping the intervening part of the path.
    const double projection_window = planning_from_previous.translation().head<2>().norm() + 0.25;
    double closest = 0.12 * 0.12;
    double arc = 0.0;
    std::size_t edge = 0;
    Vec3 projected = Vec3::Zero();
    for (std::size_t i = 1; i < points.size() && arc < projection_window; ++i)
    {
      const Vec3 delta = points[i] - points[i - 1];
      const double length = delta.norm();
      if (length < 1e-8)
        continue;
      const double offset = std::clamp(-points[i - 1].dot(delta) / length, 0.0,
                                       std::min(length, projection_window - arc));
      const Vec3 point = points[i - 1] + (offset / length) * delta;
      if (point.squaredNorm() < closest)
      {
        closest = point.squaredNorm();
        edge = i;
        projected = point;
      }
      arc += length;
    }
    if (edge == 0 || (points.back() - projected).head<2>().norm() < 4 * path_spacing_)
      return remaining;

    const auto append = [&](const Vec3 &point, const geometry_msgs::msg::Quaternion &orientation) {
      const double yaw = 2.0 * std::atan2(orientation.z, orientation.w) + yawOf(planning_from_previous);
      auto &pose = remaining.poses.emplace_back();
      pose.header = header;
      pose.pose.position = makePoint(header, point).point;
      pose.pose.orientation.z = std::sin(yaw / 2);
      pose.pose.orientation.w = std::cos(yaw / 2);
    };
    append(projected, previous.path.poses[edge - 1].pose.orientation);
    for (std::size_t i = edge; i < points.size(); ++i)
      if (i > edge || (points[i] - projected).squaredNorm() > 1e-12)
        append(points[i], previous.path.poses[i].pose.orientation);
    if (!isSampledPathFree(remaining) || !fresh(previous.created, Clock::now(), path_reuse_timeout_))
      remaining.poses.clear();
    return remaining;
  }

  MotionBlockInfo evaluateCurrentMotion(const OdometrySample &odom,
                                        const Eigen::Isometry3d &planning_from_world) const
  {
    MotionBlockInfo info;
    const Eigen::Matrix3d planning_from_body =
        planning_from_world.linear() * odom.world_from_body.linear();
    info.velocity = (planning_from_body * odom.linear_velocity).head<2>();
    info.yaw_rate = (planning_from_body * odom.angular_velocity).z();
    // Allow for the next planning cycle and for a stop to take effect.
    const double duration = 2.0 * replan_period_;
    const double speed = info.velocity.norm();
    const double travel = speed * duration;
    const double turn = info.yaw_rate * duration;
    if (!std::isfinite(travel) || travel >= usable_radius_ || !std::isfinite(turn) ||
        std::abs(turn) > std::acos(-1.0))
    {
      info.blocked = true;
      return info;
    }

    const double corner_travel =
        travel + 0.5 * std::hypot(footprint_length_, footprint_width_) * std::abs(turn);
    const double step = std::min(map_->getResolution() * 0.5, 0.1);
    const auto steps = static_cast<std::size_t>(std::max(1.0, std::ceil(corner_travel / step)));
    for (std::size_t i = 0; i <= steps; ++i)
    {
      const double time = duration * static_cast<double>(i) / steps;
      const double half_turn = info.yaw_rate * time * 0.5;
      const double scale = std::abs(half_turn) < 1e-8 ? 1.0 : std::sin(half_turn) / half_turn;
      const Eigen::Vector2d center = Eigen::Rotation2Dd(half_turn) * (time * scale * info.velocity);
      const double yaw = 2.0 * half_turn;
      if (!map_->isFootprintFree(center, yaw, footprint_length_, footprint_width_))
      {
        info.blocked = true;
        info.sweep_step = static_cast<int>(i);
        info.hit = map_->findFootprintObstacle(center, yaw, footprint_length_, footprint_width_);
        info.stationary_only = info.hit && i == 0 && speed < 0.05 && std::abs(info.yaw_rate) < 0.1;
        return info;
      }
    }
    return info;
  }

  Path planClearanceEscape(const Header &header, const Vec3 &goal,
                           const FootprintHit &initial_hit) const
  {
    const double hit_distance = initial_hit.obstacle_point.norm();
    Eigen::Vector2d away = Eigen::Vector2d::UnitX();
    if (hit_distance > 1e-6)
      away = -initial_hit.obstacle_point / hit_distance;
    const double angle = std::acos(-1.0) / 6.0;
    const Eigen::Vector2d directions[] = {
      away, Eigen::Rotation2Dd(angle) * away, Eigen::Rotation2Dd(-angle) * away,
      Eigen::Rotation2Dd(2.0 * angle) * away, Eigen::Rotation2Dd(-2.0 * angle) * away,
      {1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}
    };
    const double step = std::min(map_->getResolution() * 0.5, 0.05);
    const auto clearanceAlong = [&](const Eigen::Vector2d &direction, double distance)
        -> std::optional<double> {
      double clearance = initial_hit.clearance;
      const auto steps = static_cast<std::size_t>(std::ceil(distance / step));
      for (std::size_t i = 1; i <= steps; ++i)
      {
        const Eigen::Vector2d center = (distance * (static_cast<double>(i) / steps)) * direction;
        if (center.norm() >= usable_radius_ ||
            map_->getInflateOccupancy({center.x(), center.y(), 0.0}) != 0)
          return std::nullopt;
        const auto hit = map_->findFootprintObstacle(center, 0.0, footprint_length_, footprint_width_);
        if (!hit && !map_->isFootprintFree(center, 0.0, footprint_length_, footprint_width_))
          return std::nullopt;
        const double sample_clearance = hit ? hit->clearance : std::numeric_limits<double>::infinity();
        if (sample_clearance < clearance - 1e-6)
          return std::nullopt;
        clearance = sample_clearance;
      }
      return clearance;
    };

    const double goal_norm = goal.norm();
    Eigen::Vector2d goal_dir = Eigen::Vector2d::Zero();
    if (goal_norm > 1e-6)
      goal_dir = goal.head<2>() / goal_norm;
    std::optional<std::tuple<bool, double, double>> best_score;
    Eigen::Vector2d best_direction = Eigen::Vector2d::Zero();
    for (const auto &direction : directions)
      for (const double distance : {0.15, 0.25, 0.35, 0.45})
      {
        const auto clearance = clearanceAlong(direction, distance);
        if (!clearance || *clearance < initial_hit.clearance + 0.02)
          continue;
        const auto score = std::make_tuple(std::isinf(*clearance), -distance, direction.dot(goal_dir));
        if (!best_score || score > *best_score)
        {
          best_score = score;
          best_direction = direction;
        }
      }

    Path output;
    output.header = header;
    if (!best_score)
      return output;
    const bool fully_free = std::get<0>(*best_score);
    const double distance = -std::get<1>(*best_score);
    const double yaw = std::atan2(best_direction.y(), best_direction.x());
    const auto steps = static_cast<std::size_t>(std::ceil(distance / path_spacing_));
    for (std::size_t i = 0; i <= steps; ++i)
    {
      const Eigen::Vector2d point = (distance * (static_cast<double>(i) / steps)) * best_direction;
      auto &pose = output.poses.emplace_back();
      pose.header = header;
      pose.pose.position = makePoint(header, {point.x(), point.y(), 0.0}).point;
      pose.pose.orientation.z = std::sin(yaw / 2);
      pose.pose.orientation.w = std::cos(yaw / 2);
    }
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                         "Footprint clearance escape dist=%.2f m hit=(%.3f,%.3f) "
                         "initial_clearance=%.3f m endpoint=%s",
                         distance, initial_hit.obstacle_point.x(), initial_hit.obstacle_point.y(),
                         initial_hit.clearance, fully_free ? "fully_free" : "improved");
    return output;
  }

  Path followReference(const Header &header, const ReferencePath &reference,
                       const Eigen::Isometry3d &planning_from_world)
  {
    Path output;
    output.header = header;
    std::vector<Vec3> points{Vec3::Zero()};
    for (const auto &world_point : reference.corridor(horizon_))
    {
      Vec3 point = planning_from_world * world_point;
      point.z() = 0.0;
      if (!point.allFinite() || point.norm() >= usable_radius_)
        return output;
      const Vec3 delta = point - points.back();
      if (delta.norm() <= 1e-8)
        continue;
      if (!isFootprintSegmentFree(points.back().head<2>(), delta.head<2>(),
                                  std::atan2(delta.y(), delta.x())))
        return output;
      points.push_back(point);
    }
    if (points.size() < 2)
      return output;
    for (std::size_t i = 1; i < points.size(); ++i)
    {
      const Vec3 delta = points[i] - points[i - 1];
      const auto count = static_cast<std::size_t>(std::ceil(delta.norm() / path_spacing_));
      const double yaw = std::atan2(delta.y(), delta.x());
      for (std::size_t j = i == 1 ? 0 : 1; j <= count; ++j)
      {
        const Vec3 point = points[i - 1] + (static_cast<double>(j) / count) * delta;
        auto &pose = output.poses.emplace_back();
        pose.header = header;
        pose.pose.position = makePoint(header, point).point;
        pose.pose.orientation.z = std::sin(yaw / 2);
        pose.pose.orientation.w = std::cos(yaw / 2);
      }
    }
    return output;
  }

  bool eventReady(Clock::time_point tick, const Path::ConstSharedPtr &leased_path)
  {
    if (event_session_.empty())
      return true;
    const auto observation_stamp = event_blockage_cloud_ ? stampOf(event_blockage_cloud_->header) : 0;
    const bool observation_acknowledged = observation_stamp == 0 ||
        (observation_stamp > terrain_reset_stamp_ && observation_stamp == event_path_.blockageStamp());
    if (leased_path && (!event_wait_revision_ ||
        (event_path_.revision() > *event_wait_revision_ && observation_acknowledged)))
    {
      if (event_wait_revision_)
        resetBlockage();
      event_wait_since_.reset();
      event_wait_revision_.reset();
      event_wait_block_ = MotionBlock::NONE;
      event_blockage_cloud_.reset();
      return true;
    }
    if (!event_wait_since_)
      event_wait_since_ = tick;
    if (event_wait_revision_ && (event_path_.revision() == *event_wait_revision_ || event_blockage_cloud_) &&
        tick >= next_event_request_)
    {
      publishReplan(event_wait_reason_);
      next_event_request_ = tick + std::chrono::milliseconds(200);
    }
    if (tick - *event_wait_since_ >= std::chrono::duration<double>(event_timeout_))
    {
      if (event_wait_block_ == MotionBlock::NONE)
        publishBlockage(MotionBlock::NO_PATH);
      failNavigation(tick, event_wait_block_ == MotionBlock::LOW_MOTION ?
                     MotionBlock::LOW_MOTION : MotionBlock::NO_PATH);
    }
    resetBlockage();
    return false;
  }

  Path planCycle(const std_msgs::msg::Header &header, Clock::time_point tick, const char *&stop_reason)
  {
    Path output;
    output.header = header;
    const auto stamp = stampOf(header);
    if (!localizationAllowed(stamp, tick))
    {
      if (!localization_blocked_)
        resetEnvironment(stamp, "localization_unhealthy");
      localization_blocked_ = true;
      stop_reason = "localization_unhealthy";
      return output;
    }
    localization_blocked_ = false;
    if (guard_.shouldStop(seconds(tick)) || quiesced_)
    {
      resetBlockage();
      stop_reason = "guard_stop";
      return output;
    }
    if (state_ == NavigationState::FAILED || (configured_ && state_ == NavigationState::SUCCEEDED))
    {
      requestRecovery(tick);
      return output;
    }
    if (odometry_.empty())
    {
      stop_reason = "stale_odom";
      return output;
    }
    const auto &odom = odometry_.back();
    if (!fresh(odom.stamp, stamp, odom_timeout_) || !fresh(odom.received, tick, odom_timeout_))
    {
      resetBlockage();
      stop_reason = "stale_odom";
      return output;
    }

    updateTerrain(odom, stamp, tick);
    const auto leased_path = eventOwned() ? event_path_.usable(tick, lease_timeout_) : nullptr;
    if (!eventReady(tick, leased_path))
    {
      stop_reason = "event_path_unavailable";
      return output;
    }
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
      last_lateral_side_ = 0;
      last_lateral_side_time_.reset();
      if (!reference.update(active_path ? *active_path : Path{}, odom.world_frame) &&
          active_path && !active_path->poses.empty())
      {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                            "Rejected path with frame_id '%s' in odometry world frame '%s'",
                            active_path->header.frame_id.c_str(), odom.world_frame.c_str());
      }
      adapted_path_ = active_path;
    }
    const double tolerance = configured_ ? config_.terminal_xy_tolerance : goal_tolerance_;
    const auto target = reference.select(odom.world_from_body.translation(), horizon_, tolerance,
                                         max_vertical_distance_);
    if (!target)
    {
      last_lateral_side_ = 0;
      last_lateral_side_time_.reset();
      resetBlockage();
      setState(NavigationState::IDLE);
      stop_reason = "no_reference";
      return output;
    }
    auto terminal = active_path->poses.back();
    if (configured_ && !config_.terminal_pose.header.frame_id.empty() &&
        sameGlobalFrame(config_.terminal_pose.header.frame_id, odom.world_frame))
      terminal = config_.terminal_pose;
    const auto terminal_transform = worldFromBody(terminal.pose);
    if (!sameGlobalFrame(terminal.header.frame_id, odom.world_frame) || !terminal_transform)
    {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                          "Rejected terminal pose with frame_id '%s' in odometry world frame '%s' (%s)",
                          terminal.header.frame_id.c_str(), odom.world_frame.c_str(),
                          terminal_transform ? "incompatible frame" : "invalid pose transform");
      resetBlockage();
      return output;
    }
    if (terminal.header.frame_id != odom.world_frame)
      terminal.header.frame_id = odom.world_frame;
    if (state_ != NavigationState::SUCCEEDED)
      setState(NavigationState::RUNNING);
    auto follower_goal = terminal;
    if (!target->final_approach)
    {
      follower_goal.header.stamp = header.stamp;
      follower_goal.pose.position.x = target->position.x();
      follower_goal.pose.position.y = target->position.y();
      follower_goal.pose.position.z = target->position.z();
    }
    const auto publishFollowerGoal = [&](bool final_approach) {
      goal_state_pub_->publish(String().set__data(encodeGoalState(
          {config_.task_id, config_.segment_id, follower_goal, final_approach})));
    };
    if (!terrainFresh(odom))
    {
      resetBlockage();
      publishFollowerGoal(target->final_approach);
      stop_reason = "stale_terrain";
      return output;
    }
    if (!event_session_.empty() && obstacle_policy_ == Configure::Request::OBSTACLE_AVOID &&
        reference.distanceTo(odom.world_from_body.translation()) > event_deviation_distance_)
    {
      if (!event_deviation_since_)
        event_deviation_since_ = tick;
      if (tick - *event_deviation_since_ >= std::chrono::duration<double>(event_deviation_confirm_))
      {
        publishFollowerGoal(target->final_approach);
        publishReplan("deviation");
        waitForEventReplan(tick, "deviation");
        event_deviation_since_.reset();
        stop_reason = "event_replan_pending";
        return output;
      }
    }
    else
      event_deviation_since_.reset();

    const Vec3 terminal_offset = terminal_transform->translation() - odom.world_from_body.translation();
    const bool at_terminal = target->final_approach && terminal_offset.head<2>().norm() <= tolerance &&
        std::abs(terminal_offset.z()) <= max_vertical_distance_;
    bool aligning_yaw = false;
    if (at_terminal)
    {
      const double yaw_error = std::remainder(yawOf(*terminal_transform) - yawOf(odom.world_from_body),
                                              2.0 * std::acos(-1.0));
      aligning_yaw = configured_ && config_.arrival_mode != "position_only" &&
                     std::abs(yaw_error) > config_.terminal_yaw_tolerance;
      if (!aligning_yaw)
      {
        resetBlockage();
        publishFollowerGoal(true);
        setState(NavigationState::SUCCEEDED);
        return output;
      }
    }

    setState(NavigationState::RUNNING);
    const Eigen::Isometry3d world_from_planning = worldFromLevelBody(odom.world_from_body);
    const Eigen::Isometry3d planning_from_world = world_from_planning.inverse();
    Vec3 goal = planning_from_world * target->position;
    goal.z() = 0.0;
    const double distance = goal.norm();
    if (!std::isfinite(distance) || (distance < 1e-8 && !aligning_yaw))
    {
      publishFollowerGoal(target->final_approach);
      observeMotion(tick, odom, false);
      stop_reason = "invalid_goal_distance";
      return output;
    }
    // When recovering far from a route, keep the connector inside observed terrain.
    if (distance > horizon_)
      goal *= horizon_ / distance;
    const auto corridor = reference.corridor(horizon_);
    if (!corridor.empty() && std::abs(corridor.front().z() - corridor.back().z()) > 0.2)
    {
      // Track the bends more closely while climbing so a long planar
      // shortcut cannot leave the robot below the approaching floor.
      goal = planning_from_world * reference.corridor(std::min(horizon_, 1.0)).back();
      goal.z() = 0.0;
      if (goal.norm() > horizon_)
        goal *= horizon_ / goal.norm();
    }
    const Eigen::Isometry3d planning_from_cloud = planning_from_world * terrain_->world_from_cloud;
    const auto obstacles = cropObstacles(terrain_->points, planning_from_cloud, terrain_filter_);
    publishCrop(obstacles, header, odom.world_from_body.inverse() * world_from_planning);
    std::vector<Vec3> occupied;
    occupied.reserve(obstacles.size());
    std::unordered_set<XYCell, XYCellHash> occupied_cells;
    for (const auto &obstacle : obstacles)
    {
      const Vec3 point(obstacle.position.x(), obstacle.position.y(), 0.0);
      if (!map_->isInMap(point))
        continue;
      const auto index = map_->positionToIndex(point);
      if (occupied_cells.emplace(index.x(), index.y()).second)
        occupied.push_back(point);
    }
    map_->reset();
    map_->insertPointCloud(occupied);
    auto motion = evaluateCurrentMotion(odom, planning_from_world);
    const auto dynamic_occupied = addDynamicObstacleMargin(obstacles, world_from_planning);
    map_->insertPointCloud(dynamic_occupied);

    const bool intermediate = !target->final_approach || distance > horizon_;
    Vec3 published_goal = goal;
    bool reused = false;
    bool short_approach = false;
    bool escaped = false;
    std::size_t candidates = 0, unreasonable_candidates = 0, collision_candidates = 0;

    if (aligning_yaw)
    {
      resetBlockage();
      if (map_->isFootprintFree(Eigen::Vector2d::Zero(), 0.0, footprint_length_, footprint_width_))
      {
        auto &pose = output.poses.emplace_back();
        pose.header = header;
        pose.pose.orientation.w = 1.0;
      }
      else
        stop_reason = "align_yaw_blocked";
    }
    else if (obstacle_policy_ == Configure::Request::OBSTACLE_STOP)
    {
      output = followReference(header, reference, planning_from_world);
      if (output.poses.empty())
        stop_reason = "reference_path_unusable";
    }
    else if (const bool start_occupied = map_->getInflateOccupancy(Vec3::Zero()) != 0;
             !start_occupied && !motion.blocked)
    {
      const bool sharply_off_heading = goal.x() < 0.0 || std::abs(std::atan2(goal.y(), goal.x())) > 1.2;
      // Avoid asking the follower to start reversing into a nearby rear wall.
      const bool rear_obstacle = sharply_off_heading &&
          std::any_of(obstacles.begin(), obstacles.end(), [&](const TerrainPoint &obstacle) {
            return obstacle.position.x() < 0.0 &&
                obstacle.position.x() >= -footprint_length_ / 2.0 - 2.0 * map_->getResolution() &&
                std::abs(obstacle.position.y()) <= footprint_width_ / 2.0 + 2.0 * map_->getResolution();
          });
      const auto retainRemainingPath = [&] {
        output = remainingPath(header, planning_from_world, active_path, bool(leased_path), !intermediate);
        reused = !output.poses.empty();
        if (reused)
          published_goal = positionOf(output.poses.back().pose.position);
      };
      if (!rear_obstacle)
        retainRemainingPath();
      const double cost_threshold = terrain_filter_.cost_traversity_thresh;
      const double cost_range = cost_threshold - terrain_filter_.obstacle_height_thresh;
      if (!reused && traversability_cost_weight_ > 0.0 && cost_range > 0.0)
      {
        const auto soft_points = cropSoftCostPoints(terrain_->points, planning_from_cloud, terrain_filter_);
        for (const auto &point : soft_points)
        {
          const double cost = (cost_threshold - point.intensity) / cost_range;
          map_->setSoftCost({point.position.x(), point.position.y(), 0.0}, cost);
        }
      }
      // The follower uses path geometry and manages velocity itself. Pinning
      // the measured velocity here can keep steering in the previous direction
      // on each replan even when the next free path turns back toward the route.
      const auto budget = std::chrono::duration<double>(planning_budget_);
      const auto deadline = tick + std::chrono::duration_cast<Clock::duration>(budget);
      const bool allow_progress_fallback = obstacle_policy_ == Configure::Request::OBSTACLE_AVOID &&
          goal.head<2>().norm() > 0.4;
      // Leave time for straight-path checks if the spline search exhausts its share.
      const auto fallback_budget = std::min(0.10 * budget, std::chrono::duration<double>(0.005));
      const auto spline_deadline = allow_progress_fallback ?
          deadline - std::chrono::duration_cast<Clock::duration>(fallback_budget) : deadline;
      const bool allow_short_approach = terminal_approach_fallback_ && !intermediate &&
          distance > std::max(0.8, 2.0 * tolerance);
      auto candidate_deadline = allow_short_approach ?
          tick + std::chrono::duration_cast<Clock::duration>(0.75 * budget) : spline_deadline;
      const double preferred_sign = (last_lateral_side_ != 0 && last_lateral_side_time_ &&
                                     fresh(*last_lateral_side_time_, tick, 2.0)) ?
          static_cast<double>(last_lateral_side_) : -1.0;
      const auto tryGoal = [&](const Vec3 &candidate_goal, bool pull_out = false) {
        const auto check = [&](const UniformBspline &spline) {
          auto candidate = sampleBodyPath(spline, Eigen::Isometry3d::Identity(), header, path_spacing_);
          ++candidates;
          if (!pull_out && !isReasonableGoalPath(candidate, candidate_goal))
          {
            ++unreasonable_candidates;
            return false;
          }
          if (!isSampledPathFree(candidate))
          {
            ++collision_candidates;
            return false;
          }
          output = std::move(candidate);
          return true;
        };
        if (!planner_->reboundReplan(Vec3::Zero(), candidate_goal, check, candidate_deadline,
                                     reasonableGoalPathLength(candidate_goal)))
          return false;
        published_goal = candidate_goal;
        return true;
      };
      if (output.poses.empty() && rear_obstacle)
      {
        const double bias = std::copysign(0.2, goal.y());
        for (const double forward : {0.8, 0.6, 0.45})
          if (tryGoal({forward, 0.0, 0.0}, true) || tryGoal({forward, bias, 0.0}, true) ||
              tryGoal({forward, -bias, 0.0}, true))
            break;
      }
      if (output.poses.empty() && !tryGoal(goal) && intermediate)
      {
        // Keep the original forward lookahead and try both sides of the route.
        // A free target cell alone says nothing about the approaching footprint.
        const Vec3 lateral = Vec3(-goal.y(), goal.x(), 0.0).normalized();
        const double resolution = map_->getResolution();
        const double offset_step = std::max(2.5 * resolution, 0.20);
        const double usable_radius_squared = usable_radius_ * usable_radius_;
        const double max_offset = std::sqrt(usable_radius_squared - goal.squaredNorm());
        const auto tryLateralGoal = [&](const Vec3 &candidate) {
          const double yaw = std::atan2(candidate.y(), candidate.x());
          return candidate.squaredNorm() < usable_radius_squared &&
              map_->isFootprintFree(candidate.head<2>(), yaw, footprint_length_, footprint_width_) &&
              Clock::now() < candidate_deadline && tryGoal(candidate);
        };
        constexpr int kMaxLateralOffsets = 6;
        double offset = offset_step;
        for (int offset_index = 0;
             offset_index < kMaxLateralOffsets && offset < max_offset && Clock::now() < candidate_deadline;
             ++offset_index, offset += offset_step)
          if (tryLateralGoal(goal + preferred_sign * offset * lateral) ||
              tryLateralGoal(goal - preferred_sign * offset * lateral))
            break;
      }
      if (output.poses.empty() && allow_short_approach)
      {
        // When the target footprint is obstructed, approach it in stages.
        // Re-evaluate the true terminal on each cycle and leave room to stop
        // before its occupied cells. Both stages use the same path checks.
        candidate_deadline = spline_deadline;
        for (const double fraction : {0.65, 0.45})
        {
          const auto prefix = reference.corridor(distance * fraction);
          if (prefix.empty())
            continue;
          Vec3 candidate = planning_from_world * prefix.back();
          candidate.z() = 0.0;
          if (candidate.norm() > 4 * path_spacing_ && (goal - candidate).norm() < distance &&
              tryGoal(candidate))
          {
            short_approach = true;
            break;
          }
        }
      }
      // A rear obstacle prioritizes replanning, but a still-clear remainder can bridge a failed solve.
      if (output.poses.empty() && rear_obstacle && !stop_reason &&
          obstacle_policy_ == Configure::Request::OBSTACLE_AVOID)
        retainRemainingPath();
      if (output.poses.empty() && allow_progress_fallback && Clock::now() < deadline)
      {
        output = planProgressFallback(header, goal, preferred_sign, deadline);
        if (output.poses.empty() && Clock::now() < deadline)
          output = planTopologicalFallback(header, goal, deadline);
        short_approach = !output.poses.empty();
        if (short_approach)
          published_goal = positionOf(output.poses.back().pose.position);
      }
    }
    else
    {
      constexpr double kMaxEscapePenetration = 0.10;
      if (!start_occupied && motion.blocked && motion.stationary_only && motion.hit &&
          motion.hit->clearance >= -kMaxEscapePenetration)
        output = planClearanceEscape(header, goal, *motion.hit);
      escaped = !output.poses.empty();
      if (escaped)
        published_goal = positionOf(output.poses.back().pose.position);
      else
      {
        stop_reason = start_occupied ? "start_occupied" : "current_motion_blocked";
        if (start_occupied)
        {
          motion.sweep_step = 0;
          motion.hit = map_->findFootprintObstacle(Eigen::Vector2d::Zero(), 0.0,
                                                   footprint_length_, footprint_width_);
          motion.stationary_only = motion.hit && motion.velocity.norm() < 0.05 &&
              std::abs(motion.yaw_rate) < 0.1;
        }
        char hit_description[128] = "hit=oob_or_invalid";
        if (motion.hit)
          std::snprintf(hit_description, sizeof(hit_description), "hit=(%.3f,%.3f) clearance=%.3f m",
                        motion.hit->obstacle_point.x(), motion.hit->obstacle_point.y(),
                        motion.hit->clearance);
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                             "Footprint blockage reason=%s stationary_only=%s step=%d "
                             "vel=(%.3f,%.3f) wz=%.3f %s",
                             stop_reason, motion.stationary_only ? "true" : "false", motion.sweep_step,
                             motion.velocity.x(), motion.velocity.y(), motion.yaw_rate, hit_description);
      }
    }

    auto world_header = header;
    world_header.frame_id = odom.world_frame;
    goal_pub_->publish(makePoint(world_header, world_from_planning * published_goal));
    body_goal_pub_->publish(makePoint(header, published_goal));
    if (short_approach)
    {
      follower_goal.header.stamp = header.stamp;
      const auto endpoint = makePoint(world_header, world_from_planning * published_goal);
      follower_goal.pose.position = endpoint.point;
    }
    publishFollowerGoal(target->final_approach && !short_approach);

    const auto finished = Clock::now();
    const auto finished_stamp = now().nanoseconds();
    const char *safety_stop_reason = nullptr;
    if (!terrainFresh(odom))
      safety_stop_reason = "stale_terrain";
    else if (!fresh(odom.stamp, finished_stamp, odom_timeout_) ||
             !fresh(odom.received, finished, odom_timeout_))
      safety_stop_reason = "stale_odom";
    else if (!localizationAllowed(finished_stamp, finished))
      safety_stop_reason = "localization_unhealthy";
    else if (guard_.shouldStop(seconds(finished)))
      safety_stop_reason = "guard_stop";
    else if (leased_path && !event_path_.usable(finished, lease_timeout_))
      safety_stop_reason = "event_path_unavailable";
    if (safety_stop_reason)
    {
      resetBlockage();
      if (!output.poses.empty())
        stop_reason = safety_stop_reason;
      output.poses.clear();
    }
    else if (aligning_yaw || obstacle_policy_ == Configure::Request::OBSTACLE_STOP)
    {
      resetBlockage();
    }
    else
    {
      observeMotion(tick, odom, !output.poses.empty(), &obstacles, &corridor, &world_from_planning);
      if (state_ == NavigationState::FAILED || event_wait_revision_)
      {
        if (!output.poses.empty())
          stop_reason = state_ == NavigationState::FAILED ? "navigation_failed" : "event_replan_pending";
        output.poses.clear();
      }
    }
    if (output.poses.empty() && !stop_reason)
    {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                           "Empty /local_path: replan_failed candidates=%zu unreasonable=%zu "
                           "collision=%zu goal_distance=%.2f m obstacles=%zu elapsed=%.1f ms",
                           candidates, unreasonable_candidates, collision_candidates, distance,
                           obstacles.size(), std::chrono::duration<double, std::milli>(finished - tick).count());
    }
    if (output.poses.size() >= 2 && obstacle_policy_ == Configure::Request::OBSTACLE_AVOID &&
        !short_approach && !escaped)
    {
      if (!reused)
        committed_path_ = CommittedPath{output, active_path, world_from_planning, tick, odom.world_frame,
                                        leased_path ? event_path_.session() : std::string{}, !intermediate};
      if (goal.squaredNorm() > 1e-6)
      {
        const Vec3 lateral = Vec3(-goal.y(), goal.x(), 0.0).normalized();
        double max_signed_offset = 0.0;
        for (const auto &pose : output.poses)
        {
          const double offset = lateral.dot(positionOf(pose.pose.position));
          if (std::abs(offset) > std::abs(max_signed_offset))
            max_signed_offset = offset;
        }
        if (std::abs(max_signed_offset) > 0.15)
        {
          last_lateral_side_ = max_signed_offset > 0.0 ? 1 : -1;
          last_lateral_side_time_ = tick;
        }
      }
    }
    else if (short_approach)
      committed_path_.reset();
    RCLCPP_DEBUG(get_logger(), "Planning cycle %.3f ms (%zu poses), retained=%d, terminal approach=%d",
                 std::chrono::duration<double, std::milli>(Clock::now() - tick).count(),
                 output.poses.size(), reused, short_approach);
    return output;
  }

  void maybeTriggerEventReplan()
  {
    if (!last_replan_time_ ||
        Clock::now() - *last_replan_time_ >= std::chrono::duration<double>(min_replan_period_))
      replan();
  }

  void replan()
  {
    const auto tick = Clock::now();
    last_replan_time_ = tick;
    std_msgs::msg::Header header;
    header.stamp = now();
    header.frame_id = body_frame_;
    const bool was_active = navigationActive(tick);
    try
    {
      const char *stop_reason = nullptr;
      const auto output = planCycle(header, tick, stop_reason);
      if (output.poses.empty() && stop_reason && (was_active || navigationActive(tick)))
        warnEmptyPath(stop_reason);
      if (output.poses.size() >= 2)
      {
        Header event;
        event.stamp = output.poses.front().header.stamp;
        event.frame_id = body_frame_;
        turn_preview_pub_->publish(event);
      }
      else
        committed_path_.reset();
      path_pub_->publish(output);
    }
    catch (const std::exception &error)
    {
      if (was_active || navigationActive(tick))
      {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                             "Empty /local_path: replan_exception (%s)", error.what());
      }
      if (state_ == NavigationState::RUNNING && !odometry_.empty())
        observeMotion(tick, odometry_.back(), false);
      publishStop();
    }
  }

  std::string world_frame_, body_frame_;
  double terrain_timeout_, odom_timeout_, lease_timeout_, horizon_, goal_tolerance_, path_spacing_;
  double usable_radius_, footprint_length_, footprint_width_;
  double max_vertical_distance_, dynamic_obstacle_margin_, dynamic_obstacle_max_age_;
  double replan_period_, min_replan_period_;
  double planning_budget_, path_reuse_timeout_;
  bool terminal_approach_fallback_;
  std::optional<CommittedPath> committed_path_;
  int last_lateral_side_ = 0;
  std::optional<Clock::time_point> last_lateral_side_time_;
  std::optional<Clock::time_point> last_replan_time_;
  TerrainFilter terrain_filter_;
  double traversability_cost_weight_;
  LocalGridMap::Ptr map_;
  std::unique_ptr<PlannerManager> planner_;
  std::deque<OdometrySample> odometry_;
  Cloud::ConstSharedPtr pending_cloud_;
  Clock::time_point cloud_received_{};
  std::optional<TerrainSample> terrain_;
  std::optional<TerrainObservation> previous_observation_;
  EventPathState event_path_;
  Path::ConstSharedPtr global_path_, adapted_path_;
  std::string adapted_frame_;
  ReferencePath global_reference_, event_reference_;

  bool require_health_, health_invalid_{false}, localization_blocked_{false};
  double health_timeout_;
  HealthReceiver health_;
  std::optional<Clock::time_point> health_received_;
  std::int64_t terrain_reset_stamp_{0};
  DynamicSafetyGate guard_;
  bool guard_requests_stop_;
  std::optional<std::int32_t> gait_;

  Configure::Request config_;
  bool configured_{false}, quiesced_{false};
  std::uint8_t obstacle_policy_{Configure::Request::OBSTACLE_AVOID};
  NavigationState state_{NavigationState::IDLE};
  MotionBlockMonitor monitor_;
  std::optional<double> observed_blockage_since_;
  Eigen::Vector2d observed_blockage_origin_{Eigen::Vector2d::Zero()};
  std::int64_t observed_blockage_initial_stamp_{0};
  std::optional<double> blockage_wait_since_, blockage_passable_since_;
  MotionBlock block_reason_{MotionBlock::NONE};
  bool monitor_enabled_, clear_enabled_, abort_enabled_;
  double escalation_delay_;
  std::optional<double> blocked_since_;
  std::optional<Clock::time_point> failed_at_;
  bool clear_requested_{false}, abort_requested_{false};

  rclcpp::Subscription<Health>::SharedPtr health_sub_;
  rclcpp::Subscription<Header>::SharedPtr reset_sub_;
  rclcpp::Subscription<Bool>::SharedPtr guard_sub_;
  rclcpp::Subscription<Gait>::SharedPtr gait_sub_;
  rclcpp::Publisher<String>::SharedPtr goal_state_pub_, obstacle_pub_;
  rclcpp::Publisher<UInt8>::SharedPtr nav_state_pub_;
  rclcpp::Publisher<Status>::SharedPtr motion_block_pub_, replan_pub_;
  rclcpp::Publisher<Cloud>::SharedPtr blockage_cloud_pub_;
  std::string event_session_, event_wait_reason_;
  double event_timeout_{0.0}, event_deviation_distance_{0.0}, event_deviation_confirm_{0.0};
  double event_blockage_confirm_{0.0}, event_blockage_max_wait_{0.0};
  bool event_periodic_{false};
  std::optional<Clock::time_point> event_wait_since_, event_deviation_since_;
  std::optional<std::int64_t> event_wait_revision_;
  Clock::time_point next_event_request_{}, next_motion_report_{};
  MotionBlock event_wait_block_{MotionBlock::NONE};
  std::optional<Cloud> event_blockage_cloud_;
  std::optional<Eigen::Vector2d> event_recovery_origin_;
  rclcpp::Service<EventConfig>::SharedPtr event_config_srv_;
  rclcpp::Service<Configure>::SharedPtr configure_srv_;
  rclcpp::Service<ObstaclePolicy>::SharedPtr obstacle_srv_;
  rclcpp::Service<NavigationTask>::SharedPtr finish_srv_, quiesce_srv_;
  rclcpp::Client<ClearLocal>::SharedPtr clear_client_;
  rclcpp::Client<NavigationTask>::SharedPtr abort_client_;

  rclcpp::Subscription<Odom>::SharedPtr odom_sub_;
  rclcpp::Subscription<Cloud>::SharedPtr terrain_sub_;
  rclcpp::Subscription<Path>::SharedPtr plan_sub_, event_plan_sub_;
  rclcpp::Subscription<Status>::SharedPtr lease_sub_;
  rclcpp::Publisher<Path>::SharedPtr path_pub_;
  rclcpp::Publisher<Header>::SharedPtr turn_preview_pub_;
  rclcpp::Publisher<Point>::SharedPtr goal_pub_, body_goal_pub_;
  rclcpp::Publisher<Cloud>::SharedPtr crop_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};
}  // namespace
}  // namespace elastic_local_planner

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  try
  {
    rclcpp::spin(std::make_shared<elastic_local_planner::PlannerNode>());
  }
  catch (const std::exception &error)
  {
    RCLCPP_FATAL(rclcpp::get_logger("elastic_local_planner_node"), "%s", error.what());
    rclcpp::shutdown();
    return EXIT_FAILURE;
  }
  rclcpp::shutdown();
  return EXIT_SUCCESS;
}
