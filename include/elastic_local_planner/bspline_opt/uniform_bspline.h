// SPDX-License-Identifier: Apache-2.0
// Adapted for standalone use from the upstream ROS 1 planner.
#ifndef ELASTIC_LOCAL_PLANNER_UNIFORM_BSPLINE_H
#define ELASTIC_LOCAL_PLANNER_UNIFORM_BSPLINE_H

#include <Eigen/Eigen>
#include <algorithm>
#include <iostream>


namespace elastic_local_planner
{
  // An implementation of non-uniform B-spline with different dimensions
  // It also represents uniform B-spline which is a special case of non-uniform
  class UniformBspline
  {
  private:
    // control points for B-spline with different dimensions.
    // Each column represents one single control point
    // The dimension is determined by the number of rows
    // e.g. B-spline with N points in 3D space -> 3xN matrix
    Eigen::MatrixXd control_points_;

    int p_{0}, n_{-1}, m_{0};     // p degree, n+1 control points, m = n+p+1
    Eigen::VectorXd u_; // knots vector
    double interval_{0.0};   // knot span \delta t

    Eigen::MatrixXd getDerivativeControlPoints() const;

    double limit_vel_, limit_acc_, feasibility_tolerance_; // physical limits and feasibility tolerance

  public:
    UniformBspline() {}
    UniformBspline(const Eigen::MatrixXd &points, const int &order, const double &interval);
    ~UniformBspline();

    Eigen::MatrixXd get_control_points(void) { return control_points_; }

    // initialize as an uniform B-spline
    void setUniformBspline(const Eigen::MatrixXd &points, const int &order, const double &interval);

    // get / set basic bspline info

    void setKnot(const Eigen::VectorXd &knot);
    Eigen::VectorXd getKnot() const;
    Eigen::MatrixXd getControlPoint() const;
    double getInterval() const;
    bool getTimeSpan(double &um, double &um_p) const;

    // compute position / derivative

    Eigen::VectorXd evaluateDeBoor(const double &u) const;                                               // use u \in [up, u_mp]
    inline Eigen::VectorXd evaluateDeBoorT(const double &t) const { return evaluateDeBoor(t + u_(p_)); } // use t \in [0, duration]
    UniformBspline getDerivative() const;

    // 3D B-spline interpolation of points in point_set, with boundary vel&acc
    // constraints
    // input : (K+2) points with boundary vel/acc; ts
    // output: (K+6) control_pts
    static void parameterizeToBspline(const double &ts, const std::vector<Eigen::Vector3d> &point_set,
                                      const std::vector<Eigen::Vector3d> &start_end_derivative,
                                      Eigen::MatrixXd &ctrl_pts);

    /* check feasibility, adjust time */

    void setPhysicalLimits(const double &vel, const double &acc, const double &tolerance);
    bool checkFeasibility(double &ratio, bool show = false);
    void lengthenTime(const double &ratio);

    /* for performance evaluation */

    double getTimeSum() const;
    double getLength(const double &res = 0.01);
    double getJerk();
    void getMeanAndMaxVel(double &mean_v, double &max_v);
    void getMeanAndMaxAcc(double &mean_a, double &max_a);

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  };
} // namespace elastic_local_planner
#endif
