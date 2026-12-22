// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <cstdint>
#include <string>

#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <nav_msgs/msg/path.hpp>

namespace elastic_local_planner
{

// Event paths carry the revision in their header stamp and can arrive before
// or after the corresponding lease.
class EventPathState
{
public:
  using Clock = std::chrono::steady_clock;

  void observeLease(const diagnostic_msgs::msg::DiagnosticStatus &message, Clock::time_point now,
                    std::uint64_t expected_task = 0, std::uint64_t expected_segment = 0,
                    const std::string &expected_session = {});
  void observePath(nav_msgs::msg::Path::ConstSharedPtr path);
  nav_msgs::msg::Path::ConstSharedPtr usable(Clock::time_point now, double timeout) const;

  bool ownedBy(std::uint64_t task, std::uint64_t segment) const
  {
    return task_ == task && segment_ == segment;
  }
  const std::string &session() const { return session_; }
  std::int64_t revision() const { return revision_; }
  std::int64_t blockageStamp() const { return blockage_stamp_; }

private:
  void acceptPending();

  std::uint64_t task_{0};
  std::uint64_t segment_{0};
  std::string session_;
  std::int64_t revision_{0};
  std::int64_t blockage_stamp_{0};
  bool tracking_{false};
  bool stopped_{false};
  Clock::time_point received_{};
  nav_msgs::msg::Path::ConstSharedPtr accepted_;
  nav_msgs::msg::Path::ConstSharedPtr pending_;
};

}  // namespace elastic_local_planner
