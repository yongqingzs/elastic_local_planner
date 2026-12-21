// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cmath>
#include <optional>

namespace elastic_local_planner
{

enum class MotionBlock {NONE, NO_PATH, LOW_MOTION};

struct MotionBlockMonitor
{
  double startup_grace{2.0};
  double no_path_timeout{3.0};
  double progress_timeout{8.0};
  double progress_distance{0.10};

  void reset()
  {
    started_.reset();
    last_progress_.reset();
    no_path_since_.reset();
  }

  MotionBlock observe(double now, double x, double y, bool path_found)
  {
    if (!started_)
      started_ = now;
    if (!last_progress_ || std::hypot(x - x_, y - y_) >= progress_distance)
    {
      last_progress_ = now;
      x_ = x;
      y_ = y;
    }
    if (path_found)
      no_path_since_.reset();
    else if (!no_path_since_)
      no_path_since_ = now;

    if (now - *started_ < startup_grace)
      return MotionBlock::NONE;
    if (no_path_since_)
      return now - *no_path_since_ >= no_path_timeout ? MotionBlock::NO_PATH : MotionBlock::NONE;
    return now - *last_progress_ >= progress_timeout ? MotionBlock::LOW_MOTION : MotionBlock::NONE;
  }

private:
  std::optional<double> started_, last_progress_, no_path_since_;
  double x_{0.0}, y_{0.0};
};

}  // namespace elastic_local_planner
