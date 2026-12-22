# elastic_local_planner

Standalone ROS 2 (Jazzy) local planner based on dynamic A* and uniform B-spline optimization, designed to drop into the existing navigation stack alongside `pathFollower`.

## Key Characteristics

- **No `local_planner` package dependency**: Pure safety, state, and lease helpers are self-contained inside this package.
- **Frame transforms**: Transforms between `world_frame_id` (`odom`) and `body_frame_id` (`body`) use `/odometry_horizon` directly.
- **Replanning**: An aligned `/terrain_map` cloud triggers a replan as soon as odometry reaches the cloud timestamp. Event triggers are spaced by at least `min_replan_period` (0.05 s by default). The wall timer checks at `replan_rate_hz` (10 Hz by default) and replans when a full watchdog period has elapsed since the last cycle.
- **Output**: Samples the optimized collision-free B-spline into body-frame `nav_msgs/msg/Path` on `/local_path` for downstream tracking.
- **Navigation contract**: Supports `/localization_health`, `/localization_reset`, optional `dynamic_safety_guard`, `/robot_gait_state`, `/local_planner/goal_state`, `/local_planner/navigation_state`, `/local_planner/motion_block_state`, `/local_planner/replan_request`, `/local_planner/configure`, `/navigation/set_obstacle_policy`, `/clear_local`, and `/multi_map_nav/abort_navigation`.

## Package Layout

- `include/elastic_local_planner/{plan_env,path_searching,bspline_opt,traj_utils,plan_manage}`: Pure C++17 planning core (`elastic_local_planner_core`).
- `include/elastic_local_planner/node/`, `src/node/`: TF-free ROS 2 node (`elastic_local_planner_node`), path adapter, event-plan lease handling, safety gates, and monitoring.
- `config/elastic_local_planner.yaml`: Default parameters tuned for ground quadruped navigation.
- `launch/elastic_local_planner.launch.py`: `config` defaults to `elastic_local_planner.yaml` under the planner's share directory. A non-empty `params_file` overrides it. `follower_config` defaults to `d1m_turn_feasible.yaml` under the follower's share directory. Both profiles accept filenames relative to their package's `config/` directory or absolute paths.
- `scripts/`: Open-loop rosbag replay (`open_loop_eval.py`) and closed-loop 2D obstacle course evaluation (`closed_loop_eval.py`).
- `test/`: Core planning GTest, path adapter GTest, and ROS 2 launch smoke test.

## Build & Test

```bash
source /opt/ros/jazzy/setup.bash
colcon build --packages-select elastic_local_planner --cmake-args -DCMAKE_BUILD_TYPE=Release
colcon test --packages-select elastic_local_planner --event-handlers console_direct+
colcon test-result --verbose
```

## Validation Summary (Dev Machine)

- **Unit & smoke tests**: 18/18 passed (zero TF topic subscriptions).
- **Open-loop replay** (zero path collisions across both recorded bags):
  - `d1mb_mppi_20261218/mppi_d1m_20261218_181637`: 1,172 frames, median 0.789 ms, p95 7.820 ms, max 42.568 ms.
  - `d1ma_braking_20261120_103529/bag`: 1,219 frames, median 0.605 ms, p95 10.967 ms, max 20.006 ms.
- **Closed-loop simulation** (paired with `pathFollower`, speed limit 1.0 m/s):
  - Center box, Slalom, Moving crossing, and Clear goal arrival all reached goal with 0 collisions and 0 stuck events.

## Notes

- Tested on the development machine (edge device currently offline). Edge CPU/memory profiling is still pending before deployment.
- With blockage confirmation enabled by the navigation segment, Elastic reports observed obstacles along the current reference corridor on `/local_planner/global_blockage`. The report uses the original terrain frame and timestamp. Navigation resumes on a newer leased path that acknowledges that observation.
- Open-loop datasets with frequent obstacles already inside the starting footprint emit empty `/local_path` safely on those frames.
- Open-loop replay requires the recorded plan to use the odometry world frame.
