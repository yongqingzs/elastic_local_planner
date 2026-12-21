#!/usr/bin/python3
# SPDX-License-Identifier: Apache-2.0
"""Run the installed planner and pathFollower through a ROS 2 obstacle course."""

import argparse
from array import array
from collections import deque
import csv
from dataclasses import dataclass
from itertools import pairwise
import json
import math
from pathlib import Path
import struct
import time

import yaml
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from geometry_msgs.msg import PointStamped, PoseStamped, Quaternion, Twist
from inspection_interfaces.srv import LocalPlannerConfigure
from nav_msgs.msg import Odometry, Path as NavPath
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header

from eval_support import ARTIFACTS, Harness, NS, planner_command, stamp

# Course geometry and D1M kinematics adapted from mppi_local_planner's evaluator.
STEP_NS = 50_000_000
DT = STEP_NS / NS
STUCK_STEPS = round(4.0 / DT)
HALF_LENGTH, HALF_WIDTH = 0.5, 0.235
GOAL_TOLERANCE = 0.30
# The pedestrian reaches the route at 6 s, near the clear-course arrival at x=5.
CROSSING_X, CROSSING_Y, CROSSING_SPEED, CROSSING_RADIUS = 5.0, -3.3, 0.55, 0.3
GRID = 0.1
SENSOR_RANGE = 4.0
CONTACT_EPSILON = 1e-12
POINT = struct.Struct('<ffff')
@dataclass(frozen=True)
class Box:
    x: float
    y: float
    width: float
    height: float

    def contains(self, x, y):
        return abs(x - self.x) <= self.width / 2 and abs(y - self.y) <= self.height / 2


@dataclass(frozen=True)
class Circle:
    x: float
    y: float
    radius: float

    def contains(self, x, y):
        return (x - self.x) ** 2 + (y - self.y) ** 2 <= self.radius ** 2


@dataclass(frozen=True)
class Scenario:
    route: tuple[tuple[float, float], ...]
    boxes: tuple[Box, ...]
    max_time: int
    yaw0: float = 0.0
    crossing: bool = False
    terrain_grid: float = GRID

    def obstacles(self, elapsed):
        if self.crossing:
            return (*self.boxes, Circle(CROSSING_X, CROSSING_Y + CROSSING_SPEED * elapsed,
                                        CROSSING_RADIUS))
        return self.boxes

def clamp(value, lower, upper):
    return min(max(value, lower), upper)


def corners(x, y, half_length, half_width, cosine=1.0, sine=0.0):
    return tuple(
        (x + cosine * u - sine * v, y + sine * u + cosine * v)
        for u, v in ((-half_length, -half_width), (half_length, -half_width),
                     (half_length, half_width), (-half_length, half_width))
    )


def point_segment_distance(point, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    px, py = point[0] - a[0], point[1] - a[1]
    t = clamp((px * dx + py * dy) / (dx * dx + dy * dy), 0.0, 1.0)
    return math.hypot(px - t * dx, py - t * dy)


def clearance(robot, obstacle):
    """Return Euclidean shape separation, with zero for contact or overlap."""
    cosine, sine = math.cos(robot.yaw), math.sin(robot.yaw)
    dx, dy = obstacle.x - robot.x, obstacle.y - robot.y
    if isinstance(obstacle, Circle):
        u, v = cosine * dx + sine * dy, -sine * dx + cosine * dy
        gap = math.hypot(max(abs(u) - HALF_LENGTH, 0.0), max(abs(v) - HALF_WIDTH, 0.0))
        separation = gap - obstacle.radius
        return separation if separation > CONTACT_EPSILON else 0.0

    # The separating axis test detects both edge intersections and containment.
    for u, v in ((1.0, 0.0), (0.0, 1.0), (cosine, sine), (-sine, cosine)):
        robot_radius = (HALF_LENGTH * abs(u * cosine + v * sine) +
                        HALF_WIDTH * abs(-u * sine + v * cosine))
        box_radius = abs(u) * obstacle.width / 2 + abs(v) * obstacle.height / 2
        if abs(dx * u + dy * v) > robot_radius + box_radius + CONTACT_EPSILON:
            break
    else:
        return 0.0

    footprint = corners(robot.x, robot.y, HALF_LENGTH, HALF_WIDTH, cosine, sine)
    box = corners(obstacle.x, obstacle.y, obstacle.width / 2, obstacle.height / 2)
    return min(
        point_segment_distance(point, a, b)
        for vertices, polygon in ((footprint, box), (box, footprint))
        for point in vertices
        for a, b in pairwise((*polygon, polygon[0]))
    )


@dataclass
class Robot:
    x: float
    y: float
    yaw: float
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0

    def advance(self, command):
        # Nominal D1M profile: ax in [-6.6, 1.2], ay in [-1.2, 1.2], |az| <= 2.5.
        vy_lo, vy_hi = self.vy - 1.2 * DT, self.vy + 1.2 * DT
        wz_lo, wz_hi = self.wz - 2.5 * DT, self.wz + 2.5 * DT
        # Limit forward acceleration while lateral or yaw velocity settles.
        lowest_yaw = abs(clamp(0.0, wz_lo, wz_hi))
        speed_cap = 2.2 if lowest_yaw <= 0.5 else 2.0 * (1.5 - lowest_yaw)
        if clamp(0.0, vy_lo, vy_hi) != 0.0:
            speed_cap = min(speed_cap, 1.0)
        self.vx = clamp(command.linear.x, max(-0.5, -speed_cap, self.vx - 6.6 * DT),
                        min(speed_cap, self.vx + 1.2 * DT))
        lateral_cap = 0.5 if abs(self.vx) <= 1.0 else 0.0
        yaw_cap = max(0.5, 1.5 - 0.5 * abs(self.vx))
        self.vy = clamp(clamp(command.linear.y, vy_lo, vy_hi), -lateral_cap, lateral_cap)
        self.wz = clamp(clamp(command.angular.z, wz_lo, wz_hi), -yaw_cap, yaw_cap)

        # Integrate the constant body-frame twist over the step.
        half_turn = self.wz * DT / 2
        scale = DT * math.sin(half_turn) / half_turn if half_turn else DT
        heading = self.yaw + half_turn
        self.x += scale * (self.vx * math.cos(heading) - self.vy * math.sin(heading))
        self.y += scale * (self.vx * math.sin(heading) + self.vy * math.cos(heading))
        self.yaw = math.remainder(self.yaw + 2 * half_turn, math.tau)


def orientation(yaw):
    return Quaternion(z=math.sin(yaw / 2), w=math.cos(yaw / 2))


def make_plan(route):
    plan = NavPath(header=Header(frame_id='world'))
    for a, b in pairwise(route):
        rotation = orientation(math.atan2(b[1] - a[1], b[0] - a[0]))
        steps = math.ceil(math.dist(a, b) / GRID)
        for i in range(steps):
            pose = PoseStamped(header=Header(frame_id='world'))
            pose.pose.position.x = a[0] + (b[0] - a[0]) * i / steps
            pose.pose.position.y = a[1] + (b[1] - a[1]) * i / steps
            pose.pose.orientation = rotation
            plan.poses.append(pose)
    goal = PoseStamped(header=Header(frame_id='world'))
    goal.pose.position.x, goal.pose.position.y = map(float, route[-1])
    goal.pose.orientation = plan.poses[-1].pose.orientation
    plan.poses.append(goal)
    return plan


def terrain_cloud(stamp, robot, obstacles, fields, grid):
    # Align samples to map cell centres, then express them in the moving horizon frame.
    cosine, sine = math.cos(robot.yaw), math.sin(robot.yaw)
    contains_obstacle = tuple(obstacle.contains for obstacle in obstacles)
    data = array('B')
    first_x = math.floor((robot.x - SENSOR_RANGE) / grid)
    first_y = math.floor((robot.y - SENSOR_RANGE) / grid)
    cell_count = round(2 * SENSOR_RANGE / grid) + 1
    for ix in range(first_x, first_x + cell_count):
        x = (ix + 0.5) * grid
        dx = x - robot.x
        for iy in range(first_y, first_y + cell_count):
            y = (iy + 0.5) * grid
            dy = y - robot.y
            if dx * dx + dy * dy <= SENSOR_RANGE ** 2:
                intensity = 0.0 if any(contains(x, y) for contains in contains_obstacle) else 1.0
                data.frombytes(POINT.pack(cosine * dx + sine * dy, -sine * dx + cosine * dy,
                                          0.0, intensity))
    return PointCloud2(
        header=Header(stamp=stamp, frame_id='horizon'), height=1, width=len(data) // POINT.size,
        fields=fields, is_bigendian=False, point_step=POINT.size, row_step=len(data),
        data=data, is_dense=True,
    )


COURSES = {
    'goal_arrival': Scenario(((0, 0), (4, 0)), (), 20),
    'center_box': Scenario(((0, 0), (10, 0)), (Box(4.5, 0.0, 0.8, 0.8),), 30),
    'slalom': Scenario(((0, 0), (12, 0)),
                       (Box(3.5, 0.25, 0.7, 0.7), Box(7.5, -0.25, 0.7, 0.7)), 35),
    'moving_person_crossing': Scenario(((0, 0), (10, 0)), (), 30, crossing=True),
}

FIELDS = [PointField(name=name, offset=i * 4, datatype=PointField.FLOAT32, count=1)
          for i, name in enumerate(('x', 'y', 'z', 'intensity'))]


def publish_inputs(harness, robot, plan, obstacles, sequence, grid=GRID):
    current = stamp(NS + sequence * STEP_NS)
    harness.set_time(current)
    # Clock and data use separate topics. Give the clock callback a head start.
    harness.spin_until(time.monotonic() + 0.003)
    header = Header(stamp=current, frame_id='world')
    odom = Odometry(header=header, child_frame_id='horizon')
    odom.pose.pose.position.x, odom.pose.pose.position.y = float(robot.x), float(robot.y)
    odom.pose.pose.orientation = orientation(robot.yaw)
    odom.twist.twist.linear.x, odom.twist.twist.linear.y = robot.vx, robot.vy
    odom.twist.twist.angular.z = robot.wz
    harness.odom.publish(odom)
    harness.publish_health(header, sequence)
    harness.terrain.publish(terrain_cloud(current, robot, obstacles, FIELDS, grid))
    if plan is not None:
        plan.header.stamp = current
        harness.plan.publish(plan)


class Simulation:
    def __init__(self, harness, scenario, speed_limit):
        self.harness = harness
        self.scenario = scenario
        self.speed_limit = speed_limit
        self.robot = Robot(*scenario.route[0], scenario.yaw0)
        self.plan = make_plan(scenario.route)
        self.command = Twist()
        self.commands_received = 0
        self.sequence = 0
        self.lookahead = PointStamped()
        self.path = NavPath()
        harness.node.create_subscription(Twist, '/cmd_vel', self.on_command, 1)
        harness.node.create_subscription(NavPath, '/local_path', self.on_path, 5)
        harness.node.create_subscription(PointStamped, '/local_goal', self.on_lookahead,
                                         qos_profile_sensor_data)

    def on_path(self, message):
        self.path = message

    def on_lookahead(self, message):
        self.lookahead = message

    def on_command(self, message):
        if not all(math.isfinite(v) for v in
                   (message.linear.x, message.linear.y, message.angular.z)):
            raise RuntimeError('Follower emitted a nonfinite command')
        self.command = message
        self.commands_received += 1

    def tick(self, obstacles, publish_plan=False):
        self.sequence += 1
        publish_inputs(self.harness, self.robot, self.plan if publish_plan else None,
                       obstacles, self.sequence, self.scenario.terrain_grid)

    def configure(self):
        harness = self.harness
        harness.wait_for_planner()
        def warmup():
            self.tick(self.scenario.obstacles(0))

        harness.wait(lambda: self.commands_received > 0, 'follower commands', warmup)
        terminal = self.plan.poses[-1]
        request = LocalPlannerConfigure.Request(
            task_id=1, segment_id=1, arrival_mode='position_only', reset_task_state=True,
            terminal_xy_tolerance=GOAL_TOLERANCE, terminal_yaw_tolerance=0.2,
            terminal_pose=terminal, speed_limit_mps=self.speed_limit,
        )
        for name in ('/path_follower/configure', '/local_planner/configure'):
            client = harness.node.create_client(LocalPlannerConfigure, name)
            harness.wait(client.service_is_ready, name, warmup)
            future = client.call_async(request)
            harness.wait(future.done, f'{name} response', warmup)
            response = future.result()
            harness.node.destroy_client(client)
            if not response.success:
                raise RuntimeError(f'{name} rejected configuration: {response.message}')

    def run(self, trace):
        self.configure()
        scenario, robot, harness = self.scenario, self.robot, self.harness
        start = (robot.x, robot.y)
        history = deque([start], maxlen=STUCK_STEPS + 1)
        length = turn = 0.0
        nearest = math.inf
        stuck_events = 0
        stuck = False
        termination = 'timeout'
        deadline = time.monotonic()

        for step in range(round(scenario.max_time / DT) + 1):
            harness.spin_until(deadline)
            deadline = max(deadline + DT, time.monotonic())
            elapsed = step * DT
            obstacles = scenario.obstacles(elapsed)
            if step:
                robot.advance(self.command)
                turn += abs(robot.wz) * DT
            position = (robot.x, robot.y)
            length += math.dist(position, history[-1])
            history.append(position)
            nearest = min(nearest, min((clearance(robot, obstacle) for obstacle in obstacles),
                                       default=math.inf))
            if trace:
                goal = self.lookahead.point
                trace.writerow((elapsed, robot.x, robot.y, robot.yaw, robot.vx, robot.vy,
                                robot.wz, goal.x, goal.y, len(self.path.poses)))
            stuck_now = len(history) == history.maxlen and math.dist(position, history[0]) < 0.10
            stuck_events += stuck_now and not stuck
            stuck = stuck_now
            goal_reached = math.dist(position, scenario.route[-1]) <= GOAL_TOLERANCE
            if nearest <= 0:
                termination = 'collision'
                break
            if goal_reached:
                termination = 'goal_reached'
                break
            self.tick(obstacles, publish_plan=step == 0)

        return {
            'success': termination == 'goal_reached', 'goal_reached': goal_reached,
            'collisions': int(nearest <= 0), 'min_clearance_m': nearest if math.isfinite(nearest) else None,
            'elapsed_sim_s': elapsed, 'completion_time_s': elapsed if goal_reached else None,
            'path_length_m': length, 'heading_variation_rad_per_m': turn / length if length else None,
            'stuck_events': stuck_events, 'termination': termination,
            'final_xy_m': list(position), 'goal_distance_m': math.dist(position, scenario.route[-1]),
            'follower_speed_limit_mps': self.speed_limit,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenarios', nargs='+', choices=COURSES, default=list(COURSES))
    parser.add_argument('--config', type=Path, help='override installed planner YAML')
    parser.add_argument('--follower-speed-limit', type=float,
                        help='default: planner max_velocity. Use 0 for the follower profile alone')
    parser.add_argument('--output-dir', type=Path, default=ARTIFACTS)
    parser.add_argument('--trace', action='store_true', help='write per-tick trajectory CSVs')
    args = parser.parse_args()
    config = args.config or Path(get_package_share_directory('elastic_local_planner')) / (
        'config/elastic_local_planner.yaml')
    params = yaml.safe_load(config.read_text())['elastic_local_planner_node']['ros__parameters']
    speed_limit = args.follower_speed_limit
    if speed_limit is None:
        speed_limit = params['max_velocity']
    if not math.isfinite(speed_limit) or speed_limit < 0:
        parser.error('follower speed limit must be finite and nonnegative')
    prefix = Path(get_package_prefix('local_planner'))
    follower = [str(prefix / 'lib/local_planner/pathFollower'), '--ros-args',
                '--params-file', str(prefix / 'share/local_planner/config/d1m.yaml'),
                '-p', 'use_sim_time:=true', '-r', '/cmd_vel_nav:=/cmd_vel']
    results = {}
    for name in args.scenarios:
        log = args.output_dir / f'closed_{name}.log'
        with Harness('closed_loop_eval', [planner_command(config), follower], log) as harness:
            trace = None
            if args.trace:
                output = harness.enter_context((args.output_dir / f'closed_{name}.csv').open(
                    'w', newline=''))
                trace = csv.writer(output)
                trace.writerow(('elapsed_s', 'x_m', 'y_m', 'yaw_rad', 'vx_mps', 'vy_mps',
                                'wz_radps', 'lookahead_x_m', 'lookahead_y_m', 'path_poses'))
            results[name] = Simulation(harness, COURSES[name], speed_limit).run(trace)
        print(json.dumps({name: results[name]}), flush=True)
    (args.output_dir / 'closed_loop.json').write_text(json.dumps(results, indent=2) + '\n')
    return 0 if all(result['success'] for result in results.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
