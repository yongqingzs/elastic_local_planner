// SPDX-License-Identifier: Apache-2.0
#include "elastic_local_planner/node/event_path_state.hpp"

#include <charconv>
#include <string_view>
#include <tuple>
#include <utility>

namespace elastic_local_planner
{
namespace
{
template<class Integer>
bool parseInteger(std::string_view text, Integer &value)
{
  if (text.empty())
    return false;
  const auto end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, value);
  return result.ec == std::errc{} && result.ptr == end && value >= 0;
}

std::int64_t revisionOf(const nav_msgs::msg::Path &path)
{
  const auto &stamp = path.header.stamp;
  return stamp.sec >= 0 && stamp.nanosec < 1000000000u ?
      static_cast<std::int64_t>(stamp.sec) * 1000000000 + stamp.nanosec : 0;
}
}  // namespace

void EventPathState::observeLease(const diagnostic_msgs::msg::DiagnosticStatus &message,
                                  Clock::time_point now, std::uint64_t expected_task,
                                  std::uint64_t expected_segment, const std::string &expected_session)
{
  std::string_view task, segment, session, revision, blockage_stamp, detour_stamp;
  for (const auto &entry : message.values)
  {
    if (entry.key == "task_id") task = entry.value;
    else if (entry.key == "segment_id") segment = entry.value;
    else if (entry.key == "session_id") session = entry.value;
    else if (entry.key == "revision") revision = entry.value;
    else if (entry.key == "blockage_stamp_ns") blockage_stamp = entry.value;
    else if (entry.key == "detour_hold_stamp_ns") detour_stamp = entry.value;
  }
  std::uint64_t incoming_task = 0, incoming_segment = 0;
  std::int64_t incoming_revision = 0, acknowledgement = 0, detour = 0;
  const auto &state = message.message;
  if (!parseInteger(task, incoming_task) || incoming_task == 0 ||
      !parseInteger(segment, incoming_segment) || incoming_segment == 0 || session.empty() ||
      !parseInteger(revision, incoming_revision) ||
      (!blockage_stamp.empty() && !parseInteger(blockage_stamp, acknowledgement)) ||
      (!detour_stamp.empty() && !parseInteger(detour_stamp, detour)) ||
      (state != "tracking" && state != "planning" && state != "waiting" && state != "stopped"))
    return;

  if ((expected_task != 0 && (incoming_task != expected_task || incoming_segment != expected_segment)) ||
      (!expected_session.empty() && session != expected_session))
    return;

  const auto incoming_owner = std::tie(incoming_task, incoming_segment);
  const auto owner = std::tie(task_, segment_);
  if (incoming_owner < owner)
    return;
  // A standalone consumer learns ownership from the lease. An active task
  // and segment retain their session, and stopped sessions cannot revive.
  if (incoming_owner == owner)
  {
    if (session == session_)
    {
      if (stopped_ || incoming_revision < revision_)
        return;
    }
    else if (!stopped_ || incoming_revision <= revision_)
      return;
  }
  if (incoming_owner != owner || session != session_ || incoming_revision != revision_)
    accepted_.reset();
  task_ = incoming_task;
  segment_ = incoming_segment;
  session_ = session;
  revision_ = incoming_revision;
  blockage_stamp_ = acknowledgement;
  tracking_ = state == "tracking" && revision_ > 0;
  stopped_ = state == "stopped";
  received_ = now;
  if (stopped_)
    accepted_.reset();
  acceptPending();
}

void EventPathState::observePath(nav_msgs::msg::Path::ConstSharedPtr path)
{
  if (!path || path->poses.empty())
    return;
  const auto revision = revisionOf(*path);
  if (revision <= 0 || revision < revision_ || (stopped_ && revision == revision_) ||
      (pending_ && revision < revisionOf(*pending_) && revision != revision_))
    return;
  if (tracking_ && revision == revision_)
  {
    accepted_ = std::move(path);
    return;
  }
  if (!pending_ || revision >= revisionOf(*pending_))
    pending_ = std::move(path);
}

void EventPathState::acceptPending()
{
  if (!pending_)
    return;
  const auto revision = revisionOf(*pending_);
  if (tracking_ && revision == revision_)
    accepted_ = std::move(pending_);
  else if (revision < revision_ || (stopped_ && revision == revision_))
    pending_.reset();
}

nav_msgs::msg::Path::ConstSharedPtr EventPathState::usable(Clock::time_point now,
                                                          double timeout) const
{
  if (!tracking_ || now < received_ ||
      std::chrono::duration<double>(now - received_).count() > timeout)
    return {};
  return accepted_;
}

}  // namespace elastic_local_planner
