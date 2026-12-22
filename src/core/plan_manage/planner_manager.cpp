// SPDX-License-Identifier: Apache-2.0
// Adapted for standalone use from the upstream ROS 1 planner.
#include "elastic_local_planner/plan_manage/planner_manager.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace elastic_local_planner
{
namespace
{

using Vec3 = Eigen::Vector3d;
constexpr int degree = 3;
constexpr int min_segments = 6;
constexpr int max_segments = 512;

struct Boundary
{
  Vec3 position;
  Vec3 velocity;
  Vec3 acceleration;

  bool isFinite() const
  {
    return position.allFinite() && velocity.allFinite() && acceleration.allFinite();
  }
};

// For a uniform cubic, the first and last three control points determine
// the corresponding endpoint positions and their first two derivatives.
void pinBoundary(Eigen::MatrixXd &points, double interval, const Boundary &start,
                 const Boundary &goal)
{
  const auto set = [&](Eigen::Index center, const Boundary &boundary) {
    const Vec3 velocity = boundary.velocity * interval;
    const Vec3 acceleration = boundary.acceleration * interval * interval;
    points.col(center) = boundary.position - acceleration / 6;
    points.col(center - 1) = boundary.position - velocity + acceleration / 3;
    points.col(center + 1) = boundary.position + velocity + acceleration / 3;
  };
  set(1, start);
  set(points.cols() - 2, goal);
}

double timeForDistance(double distance, const PlanParameters &p)
{
  return std::max({0.1, 2 * distance / p.max_velocity,
                   std::sqrt(6 * distance / p.max_acceleration)});
}

double dynamicTimeScale(const UniformBspline &position, const PlanParameters &p)
{
  const UniformBspline velocity = position.getDerivative();
  const UniformBspline acceleration = velocity.getDerivative();
  return std::max({1.0, velocity.getControlPoint().colwise().norm().maxCoeff() / p.max_velocity,
                   std::sqrt(acceleration.getControlPoint().colwise().norm().maxCoeff() /
                             p.max_acceleration)});
}

std::vector<Vec3> resamplePolyline(const std::vector<Vec3> &path, std::size_t segments)
{
  std::vector<double> distances(path.size(), 0.0);
  for (std::size_t i = 1; i < path.size(); ++i)
    distances[i] = distances[i - 1] + (path[i] - path[i - 1]).norm();

  std::vector<Vec3> result;
  result.reserve(segments + 1);
  result.push_back(path.front());
  std::size_t edge = 1;
  for (std::size_t i = 1; i < segments; ++i)
  {
    const double distance = distances.back() * i / segments;
    while (edge + 1 < path.size() && distances[edge] <= distance)
      ++edge;
    const double fraction = (distance - distances[edge - 1]) /
                            (distances[edge] - distances[edge - 1]);
    result.push_back(path[edge - 1] + fraction * (path[edge] - path[edge - 1]));
  }
  result.push_back(path.back());
  return result;
}

} // namespace

PlannerManager::PlannerManager(LocalGridMap::Ptr map, const PlanParameters &parameters)
: map_(std::move(map)), parameters_(parameters),
  optimizer_(map_, {1.0, 1.0, 0.1, 1.0, 0.2, parameters.max_velocity,
                    parameters.max_acceleration, parameters.optimization_iterations,
                    parameters.traversability_cost_weight, parameters_.footprint_length,
                    parameters_.footprint_width, parameters_.footprint_clearance},
             parameters.search_3d),
  search_(map_, parameters.search_3d)
{
  if (!std::isfinite(parameters_.control_point_spacing) || parameters_.control_point_spacing <= 0)
    throw std::invalid_argument("Control point spacing must be finite and positive");
}

bool PlannerManager::planGlobalTraj(const Vec3 &start, const Vec3 &goal)
{
  return planGlobalTraj(start, Vec3::Zero(), Vec3::Zero(), goal, Vec3::Zero(), Vec3::Zero());
}

bool PlannerManager::planGlobalTraj(const Vec3 &start, const Vec3 &start_velocity,
                                   const Vec3 &start_acceleration, const Vec3 &goal,
                                   const Vec3 &goal_velocity, const Vec3 &goal_acceleration)
{
  if (!Boundary{start, start_velocity, start_acceleration}.isFinite() ||
      !Boundary{goal, goal_velocity, goal_acceleration}.isFinite())
    return false;

  const double duration = timeForDistance((goal - start).stableNorm(), parameters_);
  if (!std::isfinite(duration))
    return false;
  auto polynomial = PolynomialTraj::one_segment_traj_gen(
      start, start_velocity, start_acceleration, goal, goal_velocity, goal_acceleration, duration);
  polynomial.init();
  if (!polynomial.evaluate(0.0).allFinite() || !polynomial.evaluate(duration).allFinite())
    return false;
  global_ = {std::move(polynomial), duration};
  return true;
}

bool PlannerManager::reboundReplan(const Vec3 &start, const Vec3 &goal)
{
  return reboundReplan(start, goal, {});
}

bool PlannerManager::reboundReplan(const Vec3 &start, const Vec3 &goal, const TrajectoryCheck &check,
                                   DynAStar::Deadline deadline, double max_path_length)
{
  return replan(start, Vec3::Zero(), Vec3::Zero(), goal, Vec3::Zero(), Vec3::Zero(),
                nullptr, check, deadline, max_path_length);
}

bool PlannerManager::reboundReplan(const Vec3 &start_position, const Vec3 &start_velocity,
                                  const Vec3 &start_acceleration, const Vec3 &goal_position,
                                  const Vec3 &goal_velocity)
{
  return replan(start_position, start_velocity, start_acceleration, goal_position, goal_velocity,
                Vec3::Zero(), nullptr);
}

bool PlannerManager::reboundReplanFromGlobal()
{
  if (global_.duration <= 0.0)
    return false;
  const auto &trajectory = global_.position;
  const double end = global_.duration;
  return replan(trajectory.evaluate(0.0), trajectory.evaluateVel(0.0), trajectory.evaluateAcc(0.0),
                trajectory.evaluate(end), trajectory.evaluateVel(end), trajectory.evaluateAcc(end),
                &global_);
}

std::vector<Vec3> PlannerManager::searchGridPath(const Vec3 &start, const Vec3 &goal,
                                                 DynAStar::Deadline deadline, double max_path_length)
{
  if (search_.search(start, goal, false, deadline, max_path_length) != AStarResult::Success ||
      std::chrono::steady_clock::now() >= deadline)
    return {};
  return search_.getPath();
}

bool PlannerManager::replan(const Vec3 &start_position, const Vec3 &start_velocity,
                            const Vec3 &start_acceleration, const Vec3 &goal_position,
                            const Vec3 &goal_velocity, const Vec3 &goal_acceleration,
                            const GlobalTrajData *seed, const TrajectoryCheck &check,
                            DynAStar::Deadline deadline, double max_path_length)
{
  const Boundary start{start_position, start_velocity, start_acceleration};
  const Boundary goal{goal_position, goal_velocity, goal_acceleration};
  if (std::chrono::steady_clock::now() >= deadline ||
      !start.isFinite() || !goal.isFinite() || map_->getInflateOccupancy(start.position) != 0 ||
      map_->getInflateOccupancy(goal.position) != 0 ||
      start.velocity.norm() > parameters_.max_velocity ||
      goal.velocity.norm() > parameters_.max_velocity ||
      start.acceleration.norm() > parameters_.max_acceleration ||
      goal.acceleration.norm() > parameters_.max_acceleration)
    return false;

  double path_length = 0.0;
  const auto findPath = [&]() {
    if (search_.search(start.position, goal.position, false, deadline, max_path_length) !=
        AStarResult::Success)
      return false;
    const auto &path = search_.getPath();
    for (std::size_t i = 1; i < path.size(); ++i)
      path_length += (path[i] - path[i - 1]).norm();
    return path_length <= max_path_length;
  };
  // Check the detour budget before optimizing the polynomial seed.
  const bool bounded = max_path_length < std::numeric_limits<double>::infinity();
  if (bounded && !findPath())
    return false;

  auto accept = [&](Eigen::MatrixXd points, double interval) {
    // Retiming preserves geometry for zero endpoint derivatives. Re-pin the
    // endpoints after every adjustment to preserve nonzero derivatives too.
    for (int attempt = 0; attempt < 8; ++attempt)
    {
      if (std::chrono::steady_clock::now() >= deadline ||
          !std::isfinite(interval) || !BsplineOptimizer::isCollisionFree(points, *map_))
        return false;

      const UniformBspline spline(points, degree, interval);
      const double scale = dynamicTimeScale(spline, parameters_);
      if (scale <= 1.0 + 1e-8)
      {
        if (check && !check(spline))
          return false;
        setLocalTrajectory(points, interval);
        return true;
      }
      interval *= scale * 1.01;
      pinBoundary(points, interval, start, goal);
    }
    return false;
  };

  const std::vector<Vec3> derivatives{start.velocity, goal.velocity, start.acceleration,
                                      goal.acceleration};
  auto fitAndOptimize = [&](const std::vector<Vec3> &samples, double interval) {
    if (!std::isfinite(interval) || interval <= 0)
      return false;
    Eigen::MatrixXd seed;
    UniformBspline::parameterizeToBspline(interval, samples, derivatives, seed);
    if (seed.cols() <= 2 * degree || !seed.allFinite())
      return false;
    pinBoundary(seed, interval, start, goal);

    Eigen::MatrixXd optimized;
    optimizer_.initControlPoints(seed, deadline);
    if (optimizer_.BsplineOptimizeTrajRebound(optimized, interval) && accept(optimized, interval))
      return true;
    return accept(seed, interval);
  };

  const double distance = (goal.position - start.position).norm();
  if (distance <= 1e-9 && start.velocity.isZero() &&
      start.acceleration.isZero() && goal.velocity.isZero() && goal.acceleration.isZero())
  {
    const Eigen::MatrixXd points = start.position.replicate(1, 6);
    return accept(points, 1.0);
  }

  const auto segmentCount = [&](double length) {
    return static_cast<int>(std::clamp(std::ceil(length / parameters_.control_point_spacing),
                                       static_cast<double>(min_segments),
                                       static_cast<double>(max_segments)));
  };

  const double duration = seed ? seed->duration : timeForDistance(distance, parameters_);
  if (!std::isfinite(duration))
    return false;
  const int segments = segmentCount(distance);
  const double interval = duration / segments;
  const auto polynomial = seed ? seed->position : PolynomialTraj::one_segment_traj_gen(
      start.position, start.velocity, start.acceleration, goal.position, goal.velocity,
      goal.acceleration, duration);
  std::vector<Vec3> samples;
  samples.reserve(segments + 1);
  for (int i = 0; i <= segments; ++i)
    samples.push_back(polynomial.evaluate(duration * i / segments));
  if (fitAndOptimize(samples, interval))
    return true;

  if (distance <= 1e-9 || (!bounded && !findPath()))
    return false;

  const auto &path = search_.getPath();
  const auto detour_segments = segmentCount(path_length);
  if (fitAndOptimize(resamplePolyline(path, detour_segments),
                     timeForDistance(path_length, parameters_) / detour_segments))
    return true;

  // Three copies of each corner keep every cubic span on a free A* edge.
  // The spline remains C2 and comes to a momentary stop at lattice corners.
  Eigen::MatrixXd corner_points(3, 3 * path.size());
  for (std::size_t i = 0; i < path.size(); ++i)
    corner_points.middleCols(3 * i, 3).colwise() = path[i];
  const double corner_interval = timeForDistance(path_length, parameters_) / (corner_points.cols() - degree);
  pinBoundary(corner_points, corner_interval, start, goal);
  return accept(std::move(corner_points), corner_interval);
}

bool PlannerManager::planEmergencyStop(const Vec3 &stop_position)
{
  if (!map_->isInMap(stop_position))
    return false;
  Eigen::MatrixXd points(3, 6);
  points.colwise() = stop_position;
  setLocalTrajectory(points, 1.0);
  return true;
}

void PlannerManager::setLocalTrajectory(const Eigen::MatrixXd &points, double interval)
{
  UniformBspline position(points, degree, interval);
  auto velocity = position.getDerivative();
  auto acceleration = velocity.getDerivative();
  local_ = {position, velocity, acceleration, position.getTimeSum(), local_.id + 1,
            std::chrono::steady_clock::now()};
}

std::vector<Vec3> PlannerManager::samplePath(const UniformBspline &spline, double time_step)
{
  const double duration = spline.getTimeSum();
  if (!std::isfinite(time_step) || time_step <= 0 || !std::isfinite(duration) || duration <= 0)
    return {};
  if (spline.getControlPoint().rows() != 3)
    return {};

  std::vector<Vec3> points;
  const double count = std::ceil(duration / time_step);
  if (!std::isfinite(count) || count >= static_cast<double>(points.max_size()))
    throw std::length_error("Requested spline sampling exceeds storage limits");
  const auto segments = static_cast<std::size_t>(count);
  points.reserve(segments + 1);
  for (std::size_t i = 0; i < segments; ++i)
    points.push_back(spline.evaluateDeBoorT(i * time_step));
  points.push_back(spline.evaluateDeBoorT(duration));
  return points;
}

std::vector<Vec3> PlannerManager::sampleLocalPath(double time_step) const
{
  return samplePath(local_.position, time_step);
}

} // namespace elastic_local_planner
