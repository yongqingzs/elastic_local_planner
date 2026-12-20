// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <string>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nlohmann/json.hpp>

namespace bspline_local_planner {

struct GoalState {
  uint64_t task_id = 0;
  uint64_t segment_id = 0;
  geometry_msgs::msg::PoseStamped terminal_pose;
  bool final_approach = false;
};

inline std::string encodeGoalState(const GoalState& state) {
  const auto& p = state.terminal_pose.pose.position;
  const auto& q = state.terminal_pose.pose.orientation;
  const auto& h = state.terminal_pose.header;
  return nlohmann::json{{"schema_version", 1}, {"task_id", state.task_id},
      {"segment_id", state.segment_id}, {"final_approach", state.final_approach},
      {"terminal_pose", {{"frame_id", h.frame_id},
          {"stamp", {{"sec", h.stamp.sec}, {"nanosec", h.stamp.nanosec}}},
          {"position", {p.x, p.y, p.z}}, {"orientation", {q.x, q.y, q.z, q.w}}}}}.dump();
}

}  // namespace bspline_local_planner
