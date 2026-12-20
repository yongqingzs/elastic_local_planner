// SPDX-License-Identifier: Apache-2.0
// Adapted for standalone use from the upstream ROS 1 planner.
#include "bspline_local_planner/bspline_opt/gradient_descent_optimizer.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace bspline_local_planner
{

GradientDescentOptimizer::RESULT
GradientDescentOptimizer::optimize(Eigen::VectorXd &x_init_optimal, double &opt_f)
{
  if (variable_num_ <= 0 || variable_num_ != x_init_optimal.size() ||
      !x_init_optimal.allFinite() || !objfun_ || iter_limit_ <= 0 || invoke_limit_ <= 0 ||
      !std::isfinite(min_grad_) || min_grad_ <= 0)
    return FAILED;

  Eigen::VectorXd gradient(variable_num_), candidate_gradient(variable_num_);
  bool force_return = false;
  opt_f = objfun_(x_init_optimal, gradient, force_return, f_data_);
  if (force_return)
    return RETURN_BY_ORDER;
  if (!std::isfinite(opt_f) || !gradient.allFinite())
    return FAILED;

  constexpr double max_initial_movement = 0.1;
  const double max_component = gradient.cwiseAbs().maxCoeff();
  double step = max_component > max_initial_movement ? max_initial_movement / max_component : 1.0;
  int evaluations = 1;
  for (int i = 0; i < iter_limit_; ++i)
  {
    const double squared_norm = gradient.squaredNorm();
    if (squared_norm <= min_grad_ * min_grad_)
      return FIND_MIN;

    while (evaluations < invoke_limit_ && step > 0.0)
    {
      Eigen::VectorXd candidate = x_init_optimal - step * gradient;
      force_return = false;
      const double cost = objfun_(candidate, candidate_gradient, force_return, f_data_);
      ++evaluations;
      if (force_return)
        return RETURN_BY_ORDER;
      if (std::isfinite(cost) && candidate_gradient.allFinite() &&
          cost <= opt_f - 1e-4 * step * squared_norm)
      {
        Eigen::VectorXd movement = candidate - x_init_optimal;
        Eigen::VectorXd change = candidate_gradient - gradient;
        const double curvature = movement.dot(change);
        const double norm = change.squaredNorm();
        if (curvature > 0.0 && norm > 0.0)
          step = std::clamp(curvature / norm, 1e-10, 1e10);

        const double tolerance = xtol_abs_ + xtol_rel_ * x_init_optimal.norm();
        x_init_optimal = std::move(candidate);
        gradient.swap(candidate_gradient);
        opt_f = cost;
        if (gradient.norm() <= min_grad_ || (tolerance > 0.0 && movement.norm() <= tolerance))
          return FIND_MIN;
        break;
      }
      step *= 0.5;
    }
    if (evaluations >= invoke_limit_ || step == 0.0)
      return REACH_MAX_ITERATION;
  }
  return REACH_MAX_ITERATION;
}

} // namespace bspline_local_planner
