// SPDX-License-Identifier: Apache-2.0
// Adapted for standalone use from the upstream ROS 1 planner.
#pragma once

#include <functional>
#include <limits>

#include "elastic_local_planner/bspline_opt/bspline_optimizer.h"
#include "elastic_local_planner/plan_manage/plan_container.hpp"

namespace elastic_local_planner
{

class PlannerManager
{
public:
  using TrajectoryCheck = std::function<bool(const UniformBspline &)>;

  explicit PlannerManager(LocalGridMap::Ptr map = std::make_shared<LocalGridMap>(),
                          const PlanParameters &parameters = {});

  bool planGlobalTraj(const Eigen::Vector3d &start, const Eigen::Vector3d &goal);
  bool planGlobalTraj(const Eigen::Vector3d &start, const Eigen::Vector3d &start_velocity,
                      const Eigen::Vector3d &start_acceleration, const Eigen::Vector3d &goal,
                      const Eigen::Vector3d &goal_velocity, const Eigen::Vector3d &goal_acceleration);

  // Failure leaves the most recent accepted trajectory available to the caller.
  bool reboundReplan(const Eigen::Vector3d &start, const Eigen::Vector3d &goal);
  // Apply the caller's check to every candidate before accepting it.
  bool reboundReplan(const Eigen::Vector3d &start, const Eigen::Vector3d &goal,
                     const TrajectoryCheck &check,
                     DynAStar::Deadline deadline = DynAStar::Deadline::max(),
                     double max_path_length = std::numeric_limits<double>::infinity());
  bool reboundReplan(const Eigen::Vector3d &start, const Eigen::Vector3d &start_velocity,
                     const Eigen::Vector3d &start_acceleration, const Eigen::Vector3d &goal,
                     const Eigen::Vector3d &goal_velocity);

  // Seed a replan from the polynomial most recently stored by planGlobalTraj.
  bool reboundReplanFromGlobal();

  std::vector<Eigen::Vector3d> searchGridPath(const Eigen::Vector3d &start,
                                            const Eigen::Vector3d &goal,
                                            DynAStar::Deadline deadline, double max_path_length);

  // Creates the stationary hold trajectory at the supplied stop position.
  bool planEmergencyStop(const Eigen::Vector3d &stop_position);

  void resetTrajectories()
  {
    global_ = {};
    local_ = {};
  }

  static std::vector<Eigen::Vector3d> samplePath(const UniformBspline &spline, double time_step);
  std::vector<Eigen::Vector3d> sampleLocalPath(double time_step) const;
  const GlobalTrajData &globalTrajectory() const { return global_; }
  const LocalTrajData &localTrajectory() const { return local_; }
  LocalGridMap &map() { return *map_; }
  const LocalGridMap &map() const { return *map_; }

private:
  bool replan(const Eigen::Vector3d &start, const Eigen::Vector3d &start_velocity,
              const Eigen::Vector3d &start_acceleration, const Eigen::Vector3d &goal,
              const Eigen::Vector3d &goal_velocity, const Eigen::Vector3d &goal_acceleration,
              const GlobalTrajData *seed, const TrajectoryCheck &check = {},
              DynAStar::Deadline deadline = DynAStar::Deadline::max(),
              double max_path_length = std::numeric_limits<double>::infinity());
  void setLocalTrajectory(const Eigen::MatrixXd &control_points, double interval);

  LocalGridMap::Ptr map_;
  PlanParameters parameters_;
  BsplineOptimizer optimizer_;
  DynAStar search_;
  GlobalTrajData global_;
  LocalTrajData local_;
};

} // namespace elastic_local_planner
