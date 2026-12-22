// SPDX-License-Identifier: Apache-2.0
// Adapted for standalone use from the upstream ROS 1 planner.
#include "elastic_local_planner/bspline_opt/bspline_optimizer.h"
#include "elastic_local_planner/bspline_opt/lbfgs.hpp"
#include <array>
#include <limits>
#include <stdexcept>
#include <utility>
#include <algorithm>
#include <cmath>
// using namespace std;

namespace elastic_local_planner
{

  namespace
  {
    using BezierSpan = std::array<Eigen::Vector3d, 4>;

    bool isSpanFree(const BezierSpan &span, const LocalGridMap &map, int depth)
    {
      Eigen::Vector3d lower = span[0];
      Eigen::Vector3d upper = span[0];
      for (const auto &point : span)
      {
        lower = lower.cwiseMin(point);
        upper = upper.cwiseMax(point);
      }
      if (map.isBoxFree(lower, upper))
        return true;
      if (depth == 20 || map.getInflateOccupancy(span.front()) != 0 ||
          map.getInflateOccupancy(span.back()) != 0)
        return false;

      // Split the cubic at its midpoint using de Casteljau's algorithm.
      const Eigen::Vector3d a = (span[0] + span[1]) * 0.5;
      const Eigen::Vector3d b = (span[1] + span[2]) * 0.5;
      const Eigen::Vector3d c = (span[2] + span[3]) * 0.5;
      const Eigen::Vector3d d = (a + b) * 0.5;
      const Eigen::Vector3d e = (b + c) * 0.5;
      const Eigen::Vector3d middle = (d + e) * 0.5;
      return isSpanFree({span[0], a, d, middle}, map, depth + 1) &&
             isSpanFree({middle, e, c, span[3]}, map, depth + 1);
    }

    bool solverSucceeded(int result)
    {
      return result == lbfgs::LBFGS_CONVERGENCE ||
             result == lbfgs::LBFGSERR_MAXIMUMITERATION ||
             result == lbfgs::LBFGS_ALREADY_MINIMIZED ||
             result == lbfgs::LBFGS_STOP;
    }
  } // namespace

  bool BsplineOptimizer::isCollisionFree(const Eigen::MatrixXd &points, const LocalGridMap &map)
  {
    if (points.rows() != 3 || points.cols() < 4 || !points.allFinite())
      return false;
    for (Eigen::Index i = 0; i + 3 < points.cols(); ++i)
    {
      const auto a = points.col(i);
      const auto b = points.col(i + 1);
      const auto c = points.col(i + 2);
      const auto d = points.col(i + 3);
      const BezierSpan span = {(a + 4 * b + c) / 6, (2 * b + c) / 3,
                               (b + 2 * c) / 3, (b + 4 * c + d) / 6};
      if (!isSpanFree(span, map, 0))
        return false;
    }
    return true;
  }

  BsplineOptimizer::BsplineOptimizer(LocalGridMap::Ptr map, const Parameters &p, bool search_3d)
  : grid_map_(std::move(map)), a_star_(grid_map_, search_3d),
    lambda1_(p.smoothness_weight), lambda2_(p.collision_weight),
    lambda3_(p.feasibility_weight), lambda4_(p.fitness_weight),
    lambda_cost_(p.traversability_cost_weight), dist0_(p.clearance),
    max_vel_(p.max_velocity), max_acc_(p.max_acceleration), search_3d_(search_3d),
    max_iterations_(p.max_iterations), footprint_length_(p.footprint_length),
    footprint_width_(p.footprint_width), footprint_clearance_(p.footprint_clearance),
    footprint_cost_enabled_(!search_3d_ && footprint_length_ > 0.0 &&
                            footprint_width_ > 0.0 && footprint_clearance_ > 0.0)
  {
    if (!std::isfinite(lambda_cost_) || lambda_cost_ < 0.0)
      throw std::invalid_argument("Traversability cost weight must be finite and non-negative");
    if (max_iterations_ <= 0)
      throw std::invalid_argument("Optimizer iteration limit must be positive");
    for (const double value : {lambda1_, lambda2_, lambda3_, lambda4_, dist0_, max_vel_, max_acc_})
      if (!std::isfinite(value) || value <= 0)
        throw std::invalid_argument("Optimizer weights, clearance and limits must be positive");
  }

  std::vector<std::vector<Eigen::Vector3d>> BsplineOptimizer::initControlPoints(
      const Eigen::MatrixXd &points, DynAStar::Deadline deadline)
  {
    deadline_ = deadline;
    cps_.clearance = dist0_;
    cps_.resize(0);
    if (points.rows() != 3 || points.cols() <= 2 * order_ || !points.allFinite())
      return {};
    cps_.resize(points.cols());
    cps_.points = points;
    return updateCollisionDirections();
  }

  std::vector<std::vector<Eigen::Vector3d>> BsplineOptimizer::updateCollisionDirections()
  {
    std::vector<std::vector<Eigen::Vector3d>> paths;
    // Group occupied control polygon edges and use each segment's A* detour
    // to initialize the obstacle constraint directions.
    for (int i = 1; i < cps_.size; ++i)
    {
      if (std::chrono::steady_clock::now() >= deadline_)
        break;
      if (grid_map_->isSegmentFree(cps_.points.col(i - 1), cps_.points.col(i)))
        continue;
      const int first = i - 1;
      while (i + 1 < cps_.size &&
             !grid_map_->isSegmentFree(cps_.points.col(i), cps_.points.col(i + 1)))
        ++i;
      if (auto path = addCollisionDirections(first, i); !path.empty())
        paths.push_back(std::move(path));
    }
    return paths;
  }

  std::vector<Eigen::Vector3d> BsplineOptimizer::addCollisionDirections(int first, int last)
  {
    if (a_star_.search(cps_.points.col(first), cps_.points.col(last), true, deadline_) != AStarResult::Success)
      return {};
    const auto &path = a_star_.getPath();
    const Eigen::Vector3d midpoint = (cps_.points.col(first) + cps_.points.col(last)) * 0.5;
    for (int i = std::max(first, order_); i <= std::min(last, cps_.size - order_ - 1); ++i)
    {
      const Eigen::Vector3d point = cps_.points.col(i);
      Eigen::Vector3d anchor = point;
      Eigen::Vector3d tangent = cps_.points.col(i + 1) - cps_.points.col(i - 1);
      if (last == first + 1)
      {
        anchor = midpoint;
        tangent = cps_.points.col(last) - cps_.points.col(first);
      }

      // Intersect the detour with the plane normal to the local control polygon.
      Eigen::Vector3d intersection = anchor;
      double best = std::numeric_limits<double>::infinity();
      for (std::size_t j = 1; j < path.size(); ++j)
      {
        const double a = tangent.dot(path[j - 1] - anchor);
        const double b = tangent.dot(path[j] - anchor);
        if ((a < 0 && b < 0) || (a > 0 && b > 0) || std::abs(b - a) < 1e-8)
          continue;
        const Eigen::Vector3d candidate = path[j - 1] + (path[j] - path[j - 1]) * (a / (a - b));
        const double distance = (candidate - anchor).squaredNorm();
        if (distance < best)
        {
          best = distance;
          intersection = candidate;
        }
      }

      const Eigen::Vector3d offset = intersection - anchor;
      const double distance = offset.norm();
      if (distance < 1e-5)
        continue;
      const Eigen::Vector3d direction = offset / distance;
      Eigen::Vector3d base = intersection;
      for (double remaining = distance; remaining > 0; )
      {
        remaining = std::max(0.0, remaining - grid_map_->getResolution());
        const Eigen::Vector3d next = anchor + remaining * direction;
        if (grid_map_->getInflateOccupancy(next) != 0)
          break;
        base = next;
      }
      cps_.base_point[i].push_back(base);
      cps_.direction[i].push_back(direction);
    }
    return path;
  }

  int BsplineOptimizer::earlyExit(void *func_data, const double *, const double *, double, double, double, double, int, int, int)
  {
    BsplineOptimizer *opt = reinterpret_cast<BsplineOptimizer *>(func_data);


    return opt->force_stop_type_ == STOP_FOR_REBOUND || std::chrono::steady_clock::now() >= opt->deadline_;
  }

  double BsplineOptimizer::costFunctionRebound(void *func_data, const double *x, double *grad, const int n)
  {
    BsplineOptimizer *opt = reinterpret_cast<BsplineOptimizer *>(func_data);

    double cost;
    opt->combineCostRebound(x, grad, cost, n);

    opt->iter_num_ += 1;
    return cost;
  }

  double BsplineOptimizer::costFunctionRefine(void *func_data, const double *x, double *grad, const int n)
  {
    BsplineOptimizer *opt = reinterpret_cast<BsplineOptimizer *>(func_data);

    double cost;
    opt->combineCostRefine(x, grad, cost, n);

    opt->iter_num_ += 1;
    return cost;
  }

  void BsplineOptimizer::calcDistanceCostRebound(const Eigen::MatrixXd &q, double &cost,
                                                 Eigen::MatrixXd &gradient, int iter_num, double smoothness_cost)
  {
    cost = 0.0;
    int end_idx = q.cols() - order_;
    double demarcation = cps_.clearance;
    double a = 3 * demarcation, b = -3 * pow(demarcation, 2), c = pow(demarcation, 3);

    force_stop_type_ = DONT_STOP;
    if (iter_num > 3 && smoothness_cost / (cps_.size - 2 * order_) < 0.1) // 0.1 is an experimental value that indicates the trajectory is smooth enough.
    {
      check_collision_and_rebound();
    }

    /*** calculate distance cost and gradient ***/
    for (auto i = order_; i < end_idx; ++i)
    {
      for (size_t j = 0; j < cps_.direction[i].size(); ++j)
      {
        double dist = (cps_.points.col(i) - cps_.base_point[i][j]).dot(cps_.direction[i][j]);
        double dist_err = cps_.clearance - dist;
        const Eigen::Vector3d &dist_grad = cps_.direction[i][j];

        if (dist_err < 0)
        {
          /* do nothing */
        }
        else if (dist_err < demarcation)
        {
          cost += pow(dist_err, 3);
          gradient.col(i) += -3.0 * dist_err * dist_err * dist_grad;
        }
        else
        {
          cost += a * dist_err * dist_err + b * dist_err + c;
          gradient.col(i) += -(2.0 * a * dist_err + b) * dist_grad;
        }
      }
    }
    calcFootprintClearanceCost(q, cost, gradient);
  }

  void BsplineOptimizer::calcFootprintClearanceCost(const Eigen::MatrixXd &q, double &cost,
                                                    Eigen::MatrixXd &gradient)
  {
    if (!footprint_cost_enabled_)
      return;

    const double demarcation = footprint_clearance_;
    const double a = 3.0 * demarcation;
    const double b = -a * demarcation;
    const double c = demarcation * demarcation * demarcation;
    const double padded_length = footprint_length_ + 2.0 * footprint_clearance_;
    const double padded_width = footprint_width_ + 2.0 * footprint_clearance_;
    const int end_idx = q.cols() - order_;
    for (int i = order_; i < end_idx; ++i)
    {
      const Eigen::Vector2d tangent = (q.col(i + 1) - q.col(i - 1)).head<2>();
      if (tangent.squaredNorm() < 1e-8)
        continue;
      const double yaw = std::atan2(tangent.y(), tangent.x());
      const Eigen::Vector2d center = q.col(i).head<2>();
      const auto hit = grid_map_->findFootprintObstacle(center, yaw, padded_length, padded_width);
      if (!hit || hit->clearance >= 0.0)
        continue;

      const double dist_err = -hit->clearance;
      Eigen::Vector2d dir = center - hit->obstacle_point;
      if (dir.squaredNorm() < 1e-12)
        continue;
      dir.normalize();

      if (dist_err < demarcation)
      {
        cost += dist_err * dist_err * dist_err;
        gradient.col(i).head<2>() -= (3.0 * dist_err * dist_err) * dir;
      }
      else
      {
        cost += a * dist_err * dist_err + b * dist_err + c;
        gradient.col(i).head<2>() -= (2.0 * a * dist_err + b) * dir;
      }
    }
  }

  void BsplineOptimizer::calcTraversabilityCost(const Eigen::MatrixXd &q, double &cost,
                                               Eigen::MatrixXd &gradient)
  {
    cost = 0.0;
    for (int i = order_; i < cps_.size - order_; ++i)
    {
      double c;
      Eigen::Vector2d g;
      if (grid_map_->sampleSoftCostBilinear(q.col(i).head<2>(), c, g) && c > 0.0)
      {
        cost += c * c;
        gradient.col(i).head<2>() += 2.0 * c * g;
      }
    }
  }

  void BsplineOptimizer::calcFitnessCost(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient)
  {

    cost = 0.0;

    int end_idx = q.cols() - order_;

    // def: f = |x*v|^2/a^2 + |x×v|^2/b^2
    double a2 = 25, b2 = 1;
    for (auto i = order_ - 1; i < end_idx + 1; ++i)
    {
      Eigen::Vector3d x = (q.col(i - 1) + 4 * q.col(i) + q.col(i + 1)) / 6.0 - ref_pts_[i - 1];
      const Eigen::Vector3d tangent = ref_pts_[i] - ref_pts_[i - 2];
      const Eigen::Vector3d v = tangent.normalized();

      double xdotv = x.dot(v);
      Eigen::Vector3d xcrossv = x.cross(v);

      double f = pow((xdotv), 2) / a2 + pow(xcrossv.norm(), 2) / b2;
      cost += f;

      Eigen::Matrix3d m;
      m << 0, -v(2), v(1), v(2), 0, -v(0), -v(1), v(0), 0;
      Eigen::Vector3d df_dx = 2 * xdotv / a2 * v + 2 / b2 * m * xcrossv;

      gradient.col(i - 1) += df_dx / 6;
      gradient.col(i) += 4 * df_dx / 6;
      gradient.col(i + 1) += df_dx / 6;
    }
  }

  void BsplineOptimizer::calcSmoothnessCost(const Eigen::MatrixXd &q, double &cost,
                                            Eigen::MatrixXd &gradient, bool falg_use_jerk /* = true*/)
  {

    cost = 0.0;

    if (falg_use_jerk)
    {
      Eigen::Vector3d jerk, temp_j;

      for (int i = 0; i < q.cols() - 3; i++)
      {
        /* evaluate jerk */
        jerk = q.col(i + 3) - 3 * q.col(i + 2) + 3 * q.col(i + 1) - q.col(i);
        cost += jerk.squaredNorm();
        temp_j = 2.0 * jerk;
        /* jerk gradient */
        gradient.col(i + 0) += -temp_j;
        gradient.col(i + 1) += 3.0 * temp_j;
        gradient.col(i + 2) += -3.0 * temp_j;
        gradient.col(i + 3) += temp_j;
      }
    }
    else
    {
      Eigen::Vector3d acc, temp_acc;

      for (int i = 0; i < q.cols() - 2; i++)
      {
        /* evaluate acc */
        acc = q.col(i + 2) - 2 * q.col(i + 1) + q.col(i);
        cost += acc.squaredNorm();
        temp_acc = 2.0 * acc;
        /* acc gradient */
        gradient.col(i + 0) += temp_acc;
        gradient.col(i + 1) += -2.0 * temp_acc;
        gradient.col(i + 2) += temp_acc;
      }
    }
  }

  void BsplineOptimizer::calcFeasibilityCost(const Eigen::MatrixXd &q, double &cost,
                                             Eigen::MatrixXd &gradient)
  {

    //#define SECOND_DERIVATIVE_CONTINOUS

#ifdef SECOND_DERIVATIVE_CONTINOUS

    cost = 0.0;
    double demarcation = 1.0; // 1m/s, 1m/s/s
    double ar = 3 * demarcation, br = -3 * pow(demarcation, 2), cr = pow(demarcation, 3);
    double al = ar, bl = -br, cl = cr;

    /* abbreviation */
    double ts, ts_inv2, ts_inv3;
    ts = bspline_interval_;
    ts_inv2 = 1 / ts / ts;
    ts_inv3 = 1 / ts / ts / ts;

    /* velocity feasibility */
    for (int i = 0; i < q.cols() - 1; i++)
    {
      Eigen::Vector3d vi = (q.col(i + 1) - q.col(i)) / ts;

      for (int j = 0; j < 3; j++)
      {
        if (vi(j) > max_vel_ + demarcation)
        {
          double diff = vi(j) - max_vel_;
          cost += (ar * diff * diff + br * diff + cr) * ts_inv3; // multiply ts_inv3 to make vel and acc has similar magnitude

          double grad = (2.0 * ar * diff + br) / ts * ts_inv3;
          gradient(j, i + 0) += -grad;
          gradient(j, i + 1) += grad;
        }
        else if (vi(j) > max_vel_)
        {
          double diff = vi(j) - max_vel_;
          cost += pow(diff, 3) * ts_inv3;
          ;

          double grad = 3 * diff * diff / ts * ts_inv3;
          ;
          gradient(j, i + 0) += -grad;
          gradient(j, i + 1) += grad;
        }
        else if (vi(j) < -(max_vel_ + demarcation))
        {
          double diff = vi(j) + max_vel_;
          cost += (al * diff * diff + bl * diff + cl) * ts_inv3;

          double grad = (2.0 * al * diff + bl) / ts * ts_inv3;
          gradient(j, i + 0) += -grad;
          gradient(j, i + 1) += grad;
        }
        else if (vi(j) < -max_vel_)
        {
          double diff = vi(j) + max_vel_;
          cost += -pow(diff, 3) * ts_inv3;

          double grad = -3 * diff * diff / ts * ts_inv3;
          gradient(j, i + 0) += -grad;
          gradient(j, i + 1) += grad;
        }
        else
        {
          /* nothing happened */
        }
      }
    }

    /* acceleration feasibility */
    for (int i = 0; i < q.cols() - 2; i++)
    {
      Eigen::Vector3d ai = (q.col(i + 2) - 2 * q.col(i + 1) + q.col(i)) * ts_inv2;

      for (int j = 0; j < 3; j++)
      {
        if (ai(j) > max_acc_ + demarcation)
        {
          double diff = ai(j) - max_acc_;
          cost += ar * diff * diff + br * diff + cr;

          double grad = (2.0 * ar * diff + br) * ts_inv2;
          gradient(j, i + 0) += grad;
          gradient(j, i + 1) += -2 * grad;
          gradient(j, i + 2) += grad;
        }
        else if (ai(j) > max_acc_)
        {
          double diff = ai(j) - max_acc_;
          cost += pow(diff, 3);

          double grad = 3 * diff * diff * ts_inv2;
          gradient(j, i + 0) += grad;
          gradient(j, i + 1) += -2 * grad;
          gradient(j, i + 2) += grad;
        }
        else if (ai(j) < -(max_acc_ + demarcation))
        {
          double diff = ai(j) + max_acc_;
          cost += al * diff * diff + bl * diff + cl;

          double grad = (2.0 * al * diff + bl) * ts_inv2;
          gradient(j, i + 0) += grad;
          gradient(j, i + 1) += -2 * grad;
          gradient(j, i + 2) += grad;
        }
        else if (ai(j) < -max_acc_)
        {
          double diff = ai(j) + max_acc_;
          cost += -pow(diff, 3);

          double grad = -3 * diff * diff * ts_inv2;
          gradient(j, i + 0) += grad;
          gradient(j, i + 1) += -2 * grad;
          gradient(j, i + 2) += grad;
        }
        else
        {
          /* nothing happened */
        }
      }
    }

#else

    cost = 0.0;
    /* abbreviation */
    double ts, /*vm2, am2, */ ts_inv2;
    // vm2 = max_vel_ * max_vel_;
    // am2 = max_acc_ * max_acc_;

    ts = bspline_interval_;
    ts_inv2 = 1 / ts / ts;

    /* velocity feasibility */
    for (int i = 0; i < q.cols() - 1; i++)
    {
      Eigen::Vector3d vi = (q.col(i + 1) - q.col(i)) / ts;

      for (int j = 0; j < 3; j++)
      {
        if (vi(j) > max_vel_)
        {


          cost += pow(vi(j) - max_vel_, 2) * ts_inv2; // multiply ts_inv3 to make vel and acc has similar magnitude

          gradient(j, i + 0) += -2 * (vi(j) - max_vel_) / ts * ts_inv2;
          gradient(j, i + 1) += 2 * (vi(j) - max_vel_) / ts * ts_inv2;
        }
        else if (vi(j) < -max_vel_)
        {
          cost += pow(vi(j) + max_vel_, 2) * ts_inv2;

          gradient(j, i + 0) += -2 * (vi(j) + max_vel_) / ts * ts_inv2;
          gradient(j, i + 1) += 2 * (vi(j) + max_vel_) / ts * ts_inv2;
        }
        else
        {
          /* code */
        }
      }
    }

    /* acceleration feasibility */
    for (int i = 0; i < q.cols() - 2; i++)
    {
      Eigen::Vector3d ai = (q.col(i + 2) - 2 * q.col(i + 1) + q.col(i)) * ts_inv2;

      for (int j = 0; j < 3; j++)
      {
        if (ai(j) > max_acc_)
        {


          cost += pow(ai(j) - max_acc_, 2);

          gradient(j, i + 0) += 2 * (ai(j) - max_acc_) * ts_inv2;
          gradient(j, i + 1) += -4 * (ai(j) - max_acc_) * ts_inv2;
          gradient(j, i + 2) += 2 * (ai(j) - max_acc_) * ts_inv2;
        }
        else if (ai(j) < -max_acc_)
        {
          cost += pow(ai(j) + max_acc_, 2);

          gradient(j, i + 0) += 2 * (ai(j) + max_acc_) * ts_inv2;
          gradient(j, i + 1) += -4 * (ai(j) + max_acc_) * ts_inv2;
          gradient(j, i + 2) += 2 * (ai(j) + max_acc_) * ts_inv2;
        }
        else
        {
          /* code */
        }
      }

    }

#endif
  }

  void BsplineOptimizer::check_collision_and_rebound()
  {
    for (int i = order_; i < cps_.size - order_; ++i)
    {
      if (std::chrono::steady_clock::now() >= deadline_)
        return;
      if (grid_map_->getInflateOccupancy(cps_.points.col(i)) == 0 ||
          !cps_.direction[i].empty())
        continue;

      int first = i - 1;
      int last = i + 1;
      while (first > 0 && grid_map_->getInflateOccupancy(cps_.points.col(first)) != 0)
        --first;
      while (last + 1 < cps_.size && grid_map_->getInflateOccupancy(cps_.points.col(last)) != 0)
        ++last;
      const auto old_constraints = cps_.direction[i].size();
      addCollisionDirections(first, last);
      if (cps_.direction[i].size() > old_constraints)
        force_stop_type_ = STOP_FOR_REBOUND;
      i = last;
    }
  }

  bool BsplineOptimizer::BsplineOptimizeTrajRebound(Eigen::MatrixXd &optimal_points, double ts)
  {
    if (!std::isfinite(ts) || ts <= 0 || cps_.points.cols() <= 2 * order_ ||
        !cps_.points.allFinite())
      return false;

    bspline_interval_ = ts;
    if (!rebound_optimize())
      return false;
    optimal_points = cps_.points;
    return true;
  }

  bool BsplineOptimizer::BsplineOptimizeTrajRefine(const Eigen::MatrixXd &init_points,
                                                 double ts, Eigen::MatrixXd &optimal_points)
  {
    if (!std::isfinite(ts) || ts <= 0 || init_points.rows() != 3 ||
        init_points.cols() <= 2 * order_ || !init_points.allFinite())
      return false;
    cps_.points = init_points;
    bspline_interval_ = ts;
    const UniformBspline reference(init_points, order_, ts);
    ref_pts_.clear();
    for (Eigen::Index i = 0; i <= init_points.cols() - order_; ++i)
      ref_pts_.emplace_back(reference.evaluateDeBoorT(i * ts));
    if (!refine_optimize())
      return false;
    optimal_points = cps_.points;
    return true;
  }

  bool BsplineOptimizer::rebound_optimize()
  {
    variable_num_ = 3 * (cps_.size - 2 * order_);
    std::vector<double> variables(variable_num_);
    lbfgs::lbfgs_parameter_t parameters;
    lbfgs::lbfgs_load_default_parameters(&parameters);
    parameters.mem_size = 16;
    parameters.max_iterations = max_iterations_;
    parameters.g_epsilon = 0.01;

    new_lambda2_ = lambda2_;
    int collision_retries = 0;
    for (int attempt = 0; attempt < 24; ++attempt)
    {
      if (std::chrono::steady_clock::now() >= deadline_)
        return false;
      iter_num_ = 0;
      force_stop_type_ = DONT_STOP;
      std::copy_n(cps_.points.data() + 3 * order_, variable_num_, variables.data());
      double cost;
      const int result = lbfgs::lbfgs_optimize(
          variable_num_, variables.data(), &cost, costFunctionRebound, nullptr, earlyExit,
          this, &parameters);
      if (result == lbfgs::LBFGSERR_CANCELED && force_stop_type_ == STOP_FOR_REBOUND)
        continue;
      if (!solverSucceeded(result))
        return false;

      std::copy_n(variables.data(), variable_num_, cps_.points.data() + 3 * order_);
      if (isCollisionFree(cps_.points, *grid_map_))
        return true;
      if (++collision_retries >= 3)
        break;

      updateCollisionDirections();
      new_lambda2_ *= 2;
    }
    return false;
  }

  bool BsplineOptimizer::refine_optimize()
  {
    iter_num_ = 0;
    variable_num_ = 3 * (cps_.points.cols() - 2 * order_);
    std::vector<double> variables(variable_num_);
    std::copy_n(cps_.points.data() + 3 * order_, variable_num_, variables.data());

    lbfgs::lbfgs_parameter_t parameters;
    lbfgs::lbfgs_load_default_parameters(&parameters);
    parameters.mem_size = 16;
    parameters.max_iterations = max_iterations_;
    parameters.g_epsilon = 0.001;
    double cost;
    const int result = lbfgs::lbfgs_optimize(
        variable_num_, variables.data(), &cost, costFunctionRefine, nullptr, nullptr,
        this, &parameters);
    if (!solverSucceeded(result))
      return false;
    std::copy_n(variables.data(), variable_num_, cps_.points.data() + 3 * order_);
    return isCollisionFree(cps_.points, *grid_map_);
  }

  void BsplineOptimizer::combineCostRebound(const double *x, double *grad, double &f_combine, const int n)
  {

    memcpy(cps_.points.data() + 3 * order_, x, n * sizeof(x[0]));

    /* ---------- evaluate cost and gradient ---------- */
    double f_smoothness, f_distance, f_feasibility;

    Eigen::MatrixXd g_smoothness = Eigen::MatrixXd::Zero(3, cps_.size);
    Eigen::MatrixXd g_distance = Eigen::MatrixXd::Zero(3, cps_.size);
    Eigen::MatrixXd g_feasibility = Eigen::MatrixXd::Zero(3, cps_.size);

    calcSmoothnessCost(cps_.points, f_smoothness, g_smoothness);
    calcDistanceCostRebound(cps_.points, f_distance, g_distance, iter_num_, f_smoothness);
    calcFeasibilityCost(cps_.points, f_feasibility, g_feasibility);

    f_combine = lambda1_ * f_smoothness + new_lambda2_ * f_distance + lambda3_ * f_feasibility;


    Eigen::MatrixXd grad_3D = lambda1_ * g_smoothness + new_lambda2_ * g_distance +
                              lambda3_ * g_feasibility;
    if (lambda_cost_ > 0.0)
    {
      double f_cost;
      Eigen::MatrixXd g_cost = Eigen::MatrixXd::Zero(3, cps_.size);
      calcTraversabilityCost(cps_.points, f_cost, g_cost);
      f_combine += lambda_cost_ * f_cost;
      grad_3D += lambda_cost_ * g_cost;
    }
    if (!search_3d_)
      grad_3D.row(2).setZero();
    memcpy(grad, grad_3D.data() + 3 * order_, n * sizeof(grad[0]));
  }

  void BsplineOptimizer::combineCostRefine(const double *x, double *grad, double &f_combine, const int n)
  {

    memcpy(cps_.points.data() + 3 * order_, x, n * sizeof(x[0]));

    /* ---------- evaluate cost and gradient ---------- */
    double f_smoothness, f_fitness, f_feasibility;

    Eigen::MatrixXd g_smoothness = Eigen::MatrixXd::Zero(3, cps_.points.cols());
    Eigen::MatrixXd g_fitness = Eigen::MatrixXd::Zero(3, cps_.points.cols());
    Eigen::MatrixXd g_feasibility = Eigen::MatrixXd::Zero(3, cps_.points.cols());


    calcSmoothnessCost(cps_.points, f_smoothness, g_smoothness);
    calcFitnessCost(cps_.points, f_fitness, g_fitness);
    calcFeasibilityCost(cps_.points, f_feasibility, g_feasibility);

    /* ---------- convert to solver format...---------- */
    f_combine = lambda1_ * f_smoothness + lambda4_ * f_fitness + lambda3_ * f_feasibility;


    Eigen::MatrixXd grad_3D = lambda1_ * g_smoothness + lambda4_ * g_fitness +
                              lambda3_ * g_feasibility;
    if (!search_3d_)
      grad_3D.row(2).setZero();
    memcpy(grad, grad_3D.data() + 3 * order_, n * sizeof(grad[0]));
  }

} // namespace elastic_local_planner
