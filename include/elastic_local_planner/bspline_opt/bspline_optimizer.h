// SPDX-License-Identifier: Apache-2.0
// Adapted for standalone use from the upstream ROS 1 planner.
#ifndef ELASTIC_LOCAL_PLANNER_BSPLINE_OPTIMIZER_H
#define ELASTIC_LOCAL_PLANNER_BSPLINE_OPTIMIZER_H

#include <Eigen/Eigen>
#include <elastic_local_planner/path_searching/dyn_a_star.h>
#include <elastic_local_planner/bspline_opt/uniform_bspline.h>
#include <memory>
#include <vector>


namespace elastic_local_planner
{

  class ControlPoints
  {
  public:
    double clearance{0.0};
    int size{0};
    Eigen::MatrixXd points;
    std::vector<std::vector<Eigen::Vector3d>> base_point; // The point at the start of the direction vector (collision point)
    std::vector<std::vector<Eigen::Vector3d>> direction;  // Direction vector, must be normalized.

    void resize(const int size_set)
    {
      size = size_set;

      base_point.clear();
      direction.clear();

      points.resize(3, size_set);
      base_point.resize(size);
      direction.resize(size);
    }
  };

  class BsplineOptimizer
  {

  public:
    struct Parameters
    {
      double smoothness_weight{1.0};
      double collision_weight{1.0};
      double feasibility_weight{0.1};
      double fitness_weight{1.0};
      double clearance{0.2};
      double max_velocity{1.0};
      double max_acceleration{2.0};
      int max_iterations{200};
      double traversability_cost_weight{0.0};
      double footprint_length{0.0};
      double footprint_width{0.0};
      double footprint_clearance{0.08};
    };

    BsplineOptimizer(LocalGridMap::Ptr map, const Parameters &parameters, bool search_3d = false);
    static bool isCollisionFree(const Eigen::MatrixXd &points, const LocalGridMap &map);

    std::vector<std::vector<Eigen::Vector3d>> initControlPoints(
        const Eigen::MatrixXd &init_points, DynAStar::Deadline deadline = DynAStar::Deadline::max());
    bool BsplineOptimizeTrajRebound(Eigen::MatrixXd &optimal_points, double ts); // must be called after initControlPoints()
    bool BsplineOptimizeTrajRefine(const Eigen::MatrixXd &init_points, double ts, Eigen::MatrixXd &optimal_points);


  private:
    LocalGridMap::Ptr grid_map_;
    DynAStar a_star_;
    std::vector<Eigen::Vector3d> ref_pts_;

    enum FORCE_STOP_OPTIMIZE_TYPE
    {
      DONT_STOP,
      STOP_FOR_REBOUND
    } force_stop_type_;

    double bspline_interval_{0.0};
    DynAStar::Deadline deadline_{DynAStar::Deadline::max()};

    /* optimization parameters */
    static constexpr int order_ = 3;                    // bspline degree
    double lambda1_;               // jerk smoothness weight
    double lambda2_, new_lambda2_; // distance weight
    double lambda3_;               // feasibility weight
    double lambda4_;               // curve fitting
    double lambda_cost_{0.0};
    //
    double dist0_;             // safe distance
    double max_vel_, max_acc_; // dynamic limits
    bool search_3d_;
    int max_iterations_;
    double footprint_length_;
    double footprint_width_;
    double footprint_clearance_;
    bool footprint_cost_enabled_;

    int variable_num_;              // optimization variables
    int iter_num_;                  // iteration of the solver

    ControlPoints cps_;

    /* cost function */
    /* calculate each part of cost function with control points q as input */

    // q contains all control points
    void calcSmoothnessCost(const Eigen::MatrixXd &q, double &cost,
                            Eigen::MatrixXd &gradient, bool falg_use_jerk = true);
    void calcFeasibilityCost(const Eigen::MatrixXd &q, double &cost,
                             Eigen::MatrixXd &gradient);
    void calcDistanceCostRebound(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient, int iter_num, double smoothness_cost);
    void calcFootprintClearanceCost(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient);
    void calcTraversabilityCost(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient);
    void calcFitnessCost(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient);
    void check_collision_and_rebound();
    std::vector<std::vector<Eigen::Vector3d>> updateCollisionDirections();
    std::vector<Eigen::Vector3d> addCollisionDirections(int first, int last);

    static int earlyExit(void *func_data, const double *x, const double *g, const double fx, const double xnorm, const double gnorm, const double step, int n, int k, int ls);
    static double costFunctionRebound(void *func_data, const double *x, double *grad, const int n);
    static double costFunctionRefine(void *func_data, const double *x, double *grad, const int n);

    bool rebound_optimize();
    bool refine_optimize();
    void combineCostRebound(const double *x, double *grad, double &f_combine, const int n);
    void combineCostRefine(const double *x, double *grad, double &f_combine, const int n);

    /* for benchmark evaluation only */
  public:

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  };

} // namespace elastic_local_planner
#endif
