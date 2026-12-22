# SPDX-License-Identifier: Apache-2.0
from collections import deque
import json
import math
from pathlib import Path as FilePath
import re
import statistics
import struct
import time
import unittest

from ament_index_python.packages import get_package_share_directory
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from example_interfaces.srv import SetBool
from geometry_msgs.msg import PointStamped, PoseStamped
from inspection_interfaces.srv import LocalPlannerConfigure, NavigationTask
from launch import LaunchDescription
from launch_testing.actions import ReadyToTest
import launch_testing
from launch_ros.actions import Node
from nav_msgs.msg import Odometry, Path
import rclpy
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters, SetParametersAtomically
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Bool, Header, String, UInt8


def obstacle_cluster(x, y):
    return [(x, y, 0.0, 0.05), (x, y + 0.01, 0.0, 0.05)]


EVENT_REPLAN_NAMESPACE = '/event_replan_smoke'


def generate_test_description():
    params = FilePath(get_package_share_directory('elastic_local_planner'))
    planner = Node(
        package='elastic_local_planner',
        executable='elastic_local_planner_node',
        parameters=[str(params / 'config' / 'elastic_local_planner.yaml'), {
            'localization_health_enabled': True,
            'localization_health_timeout': 0.45,
            'terrain_timeout': 1.5,
            'dynamic_safety_guard_enabled': True,
            'dynamic_safety_guard_topic': '/intent_safety_guard/allow_motion',
            'dynamic_safety_guard_fail_closed': True,
            'motion_block_startup_grace': 0.15,
            'motion_block_no_path_timeout': 0.35,
            'motion_block_progress_timeout': 3.0,
            'motion_block_escalation_delay': 0.4,
            'motion_block_clear_enabled': True,
            'motion_block_abort_enabled': True,
        }],
        arguments=['--ros-args', '--log-level', 'elastic_local_planner_node:=debug'],
        output='screen',
    )
    event_planner = Node(
        package='elastic_local_planner',
        executable='elastic_local_planner_node',
        name='event_replan_smoke_planner',
        remappings=[(name, EVENT_REPLAN_NAMESPACE + name) for name in (
            '/odometry_horizon', '/terrain_map', '/plan', '/local_path',
            '/local_goal', '/local_goal_body', '/local_planner/turn_path_preview',
            '/localization_health', '/localization_reset', '/robot_gait_state',
            '/multi_map_nav/event_plan', '/multi_map_nav/event_path_lease',
            '/local_planner/navigation_state', '/local_planner/goal_state',
            '/local_planner/motion_block_state', '/local_planner/replan_request',
            '/local_planner/global_blockage',
            '/navigation/obstacle_policy_state', '/intent_safety_guard/stop_request',
            '/local_planner/configure', '/navigation/set_obstacle_policy',
            '/local_planner/enable_event_replanning', '/local_planner/quiesce',
            '/local_planner/finish',
        )],
        parameters=[{
            'replan_rate_hz': 1.0,
            'odom_timeout': 3.0,
            'terrain_timeout': 3.0,
            'localization_health_enabled': False,
        }],
        output='screen',
    )
    return LaunchDescription([planner, event_planner, ReadyToTest()]), {'planner': planner}


class TestPlannerNode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.node = rclpy.create_node('bspline_smoke_driver')
        self.addCleanup(self.node.destroy_node)
        sensor = qos_profile_sensor_data
        self.odom = self.node.create_publisher(Odometry, '/odometry_horizon', sensor)
        self.terrain = self.node.create_publisher(PointCloud2, '/terrain_map', sensor)
        self.plan = self.node.create_publisher(Path, '/plan', 5)
        self.event_plan = self.node.create_publisher(Path, '/multi_map_nav/event_plan', 5)
        self.lease = self.node.create_publisher(DiagnosticStatus, '/multi_map_nav/event_path_lease', 5)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.health = self.node.create_publisher(DiagnosticArray, '/localization_health', 1)
        self.reset = self.node.create_publisher(Header, '/localization_reset', latched)
        self.guard = self.node.create_publisher(Bool, '/intent_safety_guard/allow_motion', 1)
        self.states = []
        self.goal_states = []
        self.blocks = []
        self.replans = []
        self.blockage_clouds = []
        self.terrain_stamps = deque(maxlen=128)
        self.node.create_subscription(UInt8, '/local_planner/navigation_state',
                                      lambda msg: self.states.append(msg.data), latched)
        self.node.create_subscription(String, '/local_planner/goal_state',
                                      lambda msg: self.goal_states.append(json.loads(msg.data)), latched)
        self.node.create_subscription(DiagnosticStatus, '/local_planner/motion_block_state',
                                      self.blocks.append, 10)
        self.node.create_subscription(DiagnosticStatus, '/local_planner/replan_request',
                                      self.replans.append, 10)
        self.node.create_subscription(PointCloud2, '/local_planner/global_blockage',
                                      self.blockage_clouds.append, 5)
        self.sequence = 0
        self.health_mode = 1
        self.allow_motion = True
        self.forward_velocity = 0.0
        self.forward_offset = 0.0
        self.lateral_offset = 0.0
        self.paths = deque(maxlen=32)
        self.turn_previews = deque(maxlen=32)
        self.goals = deque(maxlen=32)
        self.body_goals = deque(maxlen=32)
        self.path_sub = self.node.create_subscription(Path, '/local_path', lambda path: self.paths.append(path), 5)
        self.turn_preview_sub = self.node.create_subscription(
            Header, '/local_planner/turn_path_preview', lambda event: self.turn_previews.append(event), 5)
        self.goal_sub = self.node.create_subscription(
            PointStamped, '/local_goal', lambda goal: self.goals.append(goal), sensor)
        self.body_goal_sub = self.node.create_subscription(
            PointStamped, '/local_goal_body', lambda goal: self.body_goals.append(goal), sensor)

    def publish_inputs(self, points, at_goal=False):
        stamp = self.node.get_clock().now().to_msg()
        if self.health_mode is not None:
            self.sequence += 1
            values = {'schema_version': '1', 'mode': str(self.health_mode),
                      'reason': 'fixture', 'source_instance': self._testMethodName,
                      'sequence': str(self.sequence), 'state_id': '1'}
            status = DiagnosticStatus(name='localization/navigation_health', values=[
                KeyValue(key=key, value=value) for key, value in values.items()])
            self.health.publish(DiagnosticArray(header=Header(stamp=stamp), status=[status]))
        self.guard.publish(Bool(data=self.allow_motion))
        self.odom.publish(self.make_odometry(stamp, at_goal))
        if points is not None:
            self.terrain_stamps.append(stamp.sec * 10**9 + stamp.nanosec)
            self.terrain.publish(self.make_cloud(stamp, points))

    def make_odometry(self, stamp, at_goal=False):
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'horizon'
        odom.pose.pose.position.x = 10.0 + self.lateral_offset
        odom.pose.pose.position.y = 4.0 if at_goal else self.forward_offset
        odom.pose.pose.orientation.z = math.sqrt(0.5)
        odom.pose.pose.orientation.w = math.sqrt(0.5)
        odom.twist.twist.linear.x = self.forward_velocity
        return odom

    @staticmethod
    def make_cloud(stamp, points):
        cloud = PointCloud2()
        cloud.header.stamp = stamp
        cloud.header.frame_id = 'horizon'
        cloud.height = 1
        cloud.width = len(points)
        cloud.fields = [
            PointField(name=name, offset=i * 4, datatype=PointField.FLOAT32, count=1)
            for i, name in enumerate(('x', 'y', 'z', 'intensity'))
        ]
        cloud.point_step = 16
        cloud.row_step = cloud.point_step * cloud.width
        cloud.data = b''.join(struct.pack('<ffff', *point) for point in points)
        return cloud

    def make_path(self, points):
        route = Path()
        route.header.frame_id = 'odom'
        route.header.stamp = self.node.get_clock().now().to_msg()
        for x, y in points:
            pose = PoseStamped()
            pose.header = route.header
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.orientation.w = 1.0
            route.poses.append(pose)
        return route

    def wait_for_path(self, points, route, condition, at_goal=False, min_delay=0.0, event=None):
        self.paths.clear()
        started = time.monotonic()
        next_publish = started
        while time.monotonic() - started < 5.0:
            if time.monotonic() >= next_publish:
                self.publish_inputs(points, at_goal)
                if route is not None:
                    self.plan.publish(route)
                if event:
                    self.event_plan.publish(event[0])
                    self.lease.publish(event[1])
                next_publish = time.monotonic() + 0.04
            rclpy.spin_once(self.node, timeout_sec=0.02)
            while self.paths:
                path = self.paths.popleft()
                if time.monotonic() - started >= min_delay and condition(path):
                    self.assertEqual(path.header.frame_id, 'body')
                    return path
        self.fail('Timed out waiting for the expected local path')

    def assert_footprint_clear(self, path, obstacle_x, obstacle_y=0.0):
        for pose in path.poses:
            point = pose.pose.position
            orientation = pose.pose.orientation
            yaw = 2.0 * math.atan2(orientation.z, orientation.w)
            dx, dy = obstacle_x - point.x, obstacle_y - point.y
            along = dx * math.cos(yaw) + dy * math.sin(yaw)
            across = -dx * math.sin(yaw) + dy * math.cos(yaw)
            self.assertTrue(abs(along) > 0.5 or abs(across) > 0.235, (along, across))
            self.assertEqual(pose.header, path.header)

    def test_event_replan_waits_for_aligned_odometry(self):
        prefix = EVENT_REPLAN_NAMESPACE
        odom_pub = self.node.create_publisher(
            Odometry, prefix + '/odometry_horizon', qos_profile_sensor_data)
        terrain_pub = self.node.create_publisher(
            PointCloud2, prefix + '/terrain_map', qos_profile_sensor_data)
        plan_pub = self.node.create_publisher(Path, prefix + '/plan', 5)
        paths = deque()
        path_sub = self.node.create_subscription(
            Path, prefix + '/local_path', lambda path: paths.append(path), 5)
        now = self.node.get_clock().now

        def spin_for(duration, ready):
            deadline = time.monotonic() + duration
            while not ready() and (remaining := deadline - time.monotonic()) > 0:
                rclpy.spin_once(self.node, timeout_sec=min(0.02, remaining))
            return bool(ready())

        publishers = (odom_pub, terrain_pub, plan_pub)
        self.assertTrue(spin_for(3.0, lambda: path_sub.get_publisher_count() and
                                 all(pub.get_subscription_count() for pub in publishers)))

        plan_pub.publish(self.make_path([(10.0, 0.0), (10.0, 4.0)]))
        paths.clear()
        self.assertTrue(spin_for(2.0, lambda: paths), 'No baseline watchdog output')
        paths.clear()

        # Synchronize with a watchdog tick and leave room for the event throttle.
        aligned_stamp = now().to_msg()
        odom_pub.publish(self.make_odometry(aligned_stamp))
        self.assertFalse(spin_for(0.08, lambda: paths))
        terrain_pub.publish(self.make_cloud(aligned_stamp, []))
        self.assertTrue(spin_for(0.25, lambda: paths), 'Aligned terrain did not trigger a replan')
        self.assertGreater(len(paths.popleft().poses), 2)
        self.assertFalse(spin_for(0.08, lambda: paths))

        ahead_stamp = now().to_msg()
        terrain_pub.publish(self.make_cloud(ahead_stamp, obstacle_cluster(0.35, 0.0)))
        self.assertFalse(spin_for(0.12, lambda: paths), 'Terrain triggered before matching odometry')
        odom_pub.publish(self.make_odometry(ahead_stamp))
        self.assertTrue(spin_for(0.25, lambda: paths), 'Matching odometry did not trigger a replan')
        self.assertFalse(paths.popleft().poses)

        terrain_pub.publish(self.make_cloud(now().to_msg(), []))
        self.assertTrue(spin_for(2.5, lambda: paths), 'Watchdog did not process buffered terrain')
        self.assertGreater(len(paths.popleft().poses), 2)

    def test_inputs_detour_and_safe_stop(self):
        route = self.make_path([(10.0, 0.0), (10.0, 4.0)])
        clear = [(1.45, 0.0, 0.0, 0.8)]
        moving = lambda path: len(path.poses) > 2
        stopped = lambda path: not path.poses

        straight = self.wait_for_path(clear, route, moving)
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            preview = next((preview for preview in self.turn_previews
                            if preview.stamp == straight.poses[0].header.stamp), None)
            if preview is not None:
                self.assertEqual(preview.frame_id, 'body')
                break
            rclpy.spin_once(self.node, timeout_sec=0.02)
        else:
            self.fail('Missing turn preview for the multi-pose path')
        self.assertAlmostEqual(straight.poses[-1].pose.position.x, 3.0, places=4)
        self.assertLess(max(abs(p.pose.position.y) for p in straight.poses), 0.01)
        deadline = time.monotonic() + 2.0
        while (not self.goals or not self.body_goals) and time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.05)
        self.assertTrue(self.goals and self.body_goals)
        self.assertEqual(self.goals[-1].header.frame_id, 'odom')
        self.assertAlmostEqual(self.goals[-1].point.x, 10.0, places=4)
        self.assertAlmostEqual(self.goals[-1].point.y, 3.0, places=4)
        self.assertEqual(self.body_goals[-1].header.frame_id, 'body')
        self.assertAlmostEqual(self.body_goals[-1].point.x, 3.0, places=4)

        subscriptions = dict(self.node.get_subscriber_names_and_types_by_node(
            'elastic_local_planner_node', '/'))
        self.assertEqual(set(subscriptions) - {'/parameter_events'}, {
            '/odometry_horizon', '/terrain_map', '/plan',
            '/multi_map_nav/event_plan', '/multi_map_nav/event_path_lease',
            '/localization_health', '/localization_reset', '/robot_gait_state',
            '/intent_safety_guard/allow_motion',
        })

        obstacle = obstacle_cluster(1.45, 0.0)
        detour = self.wait_for_path(obstacle, route, lambda path: moving(path) and
                                    max(abs(p.pose.position.y) for p in path.poses) > 0.235)
        self.assert_footprint_clear(detour, 1.45)
        occupied_lookahead = obstacle_cluster(3.0, 0.0)
        offset_path = self.wait_for_path(occupied_lookahead, route, lambda path: moving(path) and
                                         abs(path.poses[-1].pose.position.y) > 0.235)
        self.assertAlmostEqual(offset_path.poses[-1].pose.position.x, 3.0, places=4)
        self.assert_footprint_clear(offset_path, 3.0)

        # The intermediate target's inflated cell is free, but the nose clips
        # the box on the straight approach. Continue at the same lookahead.
        box = [(3.45 + 0.1 * ix, -0.35 + 0.1 * iy, 0.0, 0.05)
               for ix in range(8) for iy in range(8)]
        around_box = self.wait_for_path(box, route, lambda path: moving(path) and
                                        abs(path.poses[-1].pose.position.y) > 0.35)
        self.assertAlmostEqual(around_box.poses[-1].pose.position.x, 3.0, places=4)

        # A nearly lateral path can clear the voxel at its tangent while the
        # robot's current rear corner overlaps it. Expect a short escape away from it.
        side_route = self.make_path([(10.0, 0.0), (14.5, -4.0)])
        corner_x, corner_y = -0.49, -0.20
        rear_corner = obstacle_cluster(corner_x, corner_y)
        escape = self.wait_for_path(rear_corner, side_route, moving, min_delay=0.25)
        endpoint = escape.poses[-1].pose.position
        self.assertLess(math.hypot(endpoint.x, endpoint.y), 0.5)
        self.assertLess(endpoint.x * corner_x + endpoint.y * corner_y, 0.0)
        self.wait_for_path(obstacle_cluster(-0.35, 0.0), side_route, stopped, min_delay=0.25)

        # A clear forward path cannot immediately undo motion toward a rear obstacle.
        rear_obstacle = obstacle_cluster(-0.7, 0.0)
        self.wait_for_path(rear_obstacle, route, moving)
        self.forward_velocity = -1.2
        self.wait_for_path(rear_obstacle, route, stopped, min_delay=0.25)
        self.forward_velocity = 0.0
        self.wait_for_path(rear_obstacle, route, moving)

        terminal_route = self.make_path([(10.0, 0.0), (10.0, 3.0)])
        # The obstacle clears inflation at the goal but intersects the front of the vehicle.
        approach = self.wait_for_path(obstacle_cluster(3.48, 0.0), terminal_route,
                                      lambda path: moving(path) and path.poses[-1].pose.position.x < 2.5)
        self.assertGreater(approach.poses[-1].pose.position.x, 0.8)
        self.assert_footprint_clear(approach, 3.48)
        self.forward_offset = 2.3
        # This offset obstacle still leaves room for a safe partial approach.
        partial = self.wait_for_path(obstacle_cluster(1.18, 0.0), terminal_route, moving,
                                     min_delay=0.25)
        self.assert_footprint_clear(partial, 1.18)
        # A solid wall leaves the starting footprint clear and blocks every progress path.
        wall = [(0.72, 0.08 * i, 0.0, 0.05) for i in range(-16, 17)]
        self.wait_for_path(wall, terminal_route, stopped, min_delay=0.25)
        self.forward_offset = 0.0
        self.wait_for_path([], route, moving)

        event_route = self.make_path([(10.0, 0.0), (9.0, 3.0)])
        stamp = event_route.header.stamp
        lease = DiagnosticStatus(name='event_replanning', message='tracking')
        lease.values = [KeyValue(key=key, value=value) for key, value in {
            'task_id': '1', 'segment_id': '1', 'session_id': 'smoke',
            'revision': str(stamp.sec * 10**9 + stamp.nanosec),
        }.items()]
        self.wait_for_path(clear, route, lambda path: moving(path) and
                           path.poses[-1].pose.position.y > 0.8, event=(event_route, lease))
        self.wait_for_path(clear, route, lambda path: moving(path) and
                           abs(path.poses[-1].pose.position.y) < 0.01, min_delay=1.0)

        self.wait_for_path(clear, self.make_path([]), stopped, min_delay=0.2)
        self.wait_for_path(clear, route, moving)
        self.wait_for_path(clear, route, stopped, at_goal=True, min_delay=0.2)

        self.wait_for_path(clear, self.make_path([]), stopped, min_delay=0.2)
        self.wait_for_path(clear, route, moving)
        empty_path = self.wait_for_path(None, route, stopped, min_delay=1.5)
        deadline = time.monotonic() + 0.2
        while time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.02)
        self.assertNotIn(empty_path.header.stamp, [preview.stamp for preview in self.turn_previews])

    def test_inputs_escape_stationary_corner_graze(self):
        route = self.make_path([(10.0, 0.0), (10.0, 4.0)])
        x, y = 0.49, 0.22
        path = self.wait_for_path(obstacle_cluster(x, y), route,
                                  lambda path: len(path.poses) >= 2, min_delay=0.2)
        endpoint = path.poses[-1].pose.position
        self.assertLess(endpoint.x * x + endpoint.y * y, 0.0)
        # Clear the grazed obstacle so the shared planner node returns to normal forward planning.
        self.wait_for_path([], route, lambda path: len(path.poses) > 2 and
                           abs(path.poses[-1].pose.position.x - 3.0) < 0.05)

    def test_inputs_progress_fallback_around_pillar(self):
        self.wait_for_path([], self.make_path([]), lambda path: not path.poses, min_delay=0.2)
        route = self.make_path([(10.0, 0.0), (10.0, 2.8)])
        # The pillar occupies the full goal's inflated cell and both short approach goals.
        pillar = [(1.12 + 0.08 * ix, -0.88 + 0.08 * iy, 0.0, 0.05)
                  for ix in range(20) for iy in range(16)]
        path = self.wait_for_path(pillar, route, lambda path: len(path.poses) > 2, min_delay=0.2)
        endpoint = path.poses[-1].pose.position
        angle = math.atan2(endpoint.y, endpoint.x)
        self.assertAlmostEqual(angle, math.pi / 4, places=5)
        self.assertGreater(2.8 - math.hypot(2.8 - endpoint.x, endpoint.y), 0.15)
        self.assertLessEqual(math.hypot(endpoint.x, endpoint.y), 2.2 + 1e-6)
        for x, y, _, _ in pillar:
            self.assert_footprint_clear(path, x, y)
        self.wait_for_path([], self.make_path([]), lambda path: not path.poses, min_delay=0.2)

    def test_inputs_retain_only_clear_path_remainder(self):
        route = self.make_path([(10.0, 0.0), (10.0, 5.0)])
        initial = self.wait_for_path([], route, lambda path: len(path.poses) > 2, min_delay=0.2)
        self.assertAlmostEqual(initial.poses[-1].pose.position.x, 3.0, places=4)
        self.forward_offset = 0.15
        remainder = self.wait_for_path([], None, lambda path: len(path.poses) > 2 and
                                       abs(path.poses[-1].pose.position.x - 2.85) < 0.02)
        self.assertGreater(remainder.header.stamp.sec * 10**9 + remainder.header.stamp.nanosec,
                           initial.header.stamp.sec * 10**9 + initial.header.stamp.nanosec)
        self.wait_for_path(obstacle_cluster(0.4, 0.0), None, lambda path: not path.poses)

    def test_inputs_retain_clear_remainder_after_failed_replan_until_timeout(self):
        self.wait_for_path([], self.make_path([]), lambda path: not path.poses, min_delay=0.2)
        route = self.make_path([(10.0, 0.0), (10.0, -0.68)])
        self.wait_for_path([], route, lambda path: len(path.poses) > 2 and
                           abs(path.poses[-1].pose.position.x + 0.68) < 0.001)

        # The front wall blocks pull-out. The rear obstacles block the inflated goal
        # cell but clear the footprint along the old path, now offset in the body frame.
        self.lateral_offset = 0.042
        obstacles = [(0.65, 0.08 * i, 0.0, 0.05) for i in range(-12, 13)]
        obstacles += obstacle_cluster(-0.62, 0.29) + obstacle_cluster(-0.70, 0.29)
        remainder = self.wait_for_path(obstacles, route, lambda path: len(path.poses) > 2 and
                                       abs(path.poses[-1].pose.position.y - 0.042) < 0.001,
                                       min_delay=0.2)
        self.assertAlmostEqual(remainder.poses[-1].pose.position.x, -0.68, places=4)
        self.wait_for_path(obstacles, route, lambda path: not path.poses, min_delay=0.45)
        self.wait_for_path([], self.make_path([]), lambda path: not path.poses, min_delay=0.2)

    def test_inputs_turnaround_without_rear_obstacle(self):
        empty_route = self.make_path([])
        stopped = lambda path: not path.poses
        moving = lambda path: len(path.poses) > 2

        with self.subTest('new obstacle beside the route'):
            clear = [(4.0, 0.0, 0.0, 1.0)]
            self.wait_for_path(clear, empty_route, stopped, min_delay=0.2)
            route = self.make_path([(10.0, 0.0), (10.0, -4.0)])
            path = self.wait_for_path(clear + obstacle_cluster(-1.8, 0.85), route, moving)
            endpoint = path.poses[-1].pose.position
            self.assertAlmostEqual(endpoint.x, -3.0, places=4)
            self.assertAlmostEqual(endpoint.y, 0.0, places=4)

        with self.subTest('obstructed terminal goal'):
            obstacle = obstacle_cluster(-2.9, 0.0)
            self.wait_for_path(obstacle, empty_route, stopped, min_delay=0.2)
            route = self.make_path([(10.0, 0.0), (10.0, -2.9)])
            path = self.wait_for_path(obstacle, route, moving)
            endpoint = path.poses[-1].pose.position
            self.assertGreater(endpoint.x, -2.9)
            self.assertLess(endpoint.x, -0.8)
            self.assertAlmostEqual(endpoint.y, 0.0, places=4)

    def call(self, service, name, request):
        client = self.node.create_client(service, name)
        self.addCleanup(self.node.destroy_client, client)
        self.assertTrue(client.wait_for_service(timeout_sec=2.0))
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=2.0)
        self.assertTrue(future.done())
        return future.result()

    def configure_segment(self, segment, route):
        request = LocalPlannerConfigure.Request(
            task_id=9, segment_id=segment, reset_task_state=segment == 1,
            arrival_mode='position_only', terminal_xy_tolerance=0.2,
            terminal_pose=route.poses[-1])
        response = self.call(LocalPlannerConfigure, '/local_planner/configure', request)
        self.assertTrue(response.success, response.message)

    def set_policy(self, policy):
        request = SetParametersAtomically.Request(parameters=[
            Parameter(name=name, value=ParameterValue(
                type=ParameterType.PARAMETER_STRING, string_value=value))
            for name, value in [('policy', policy), ('command_id', 'contract-' + policy)]
        ])
        response = self.call(SetParametersAtomically, '/navigation/set_obstacle_policy', request)
        self.assertTrue(response.result.successful, response.result.reason)

    def test_navigation_contract_and_recovery(self):
        route = self.make_path([(10.0, 0.0), (10.0, 4.0)])
        moving = lambda path: len(path.poses) > 2
        stopped = lambda path: not path.poses
        self.configure_segment(1, route)
        self.wait_for_path([], route, moving)
        self.assertIn(0, self.states)
        self.assertIn(1, self.states)
        goal = next(goal for goal in reversed(self.goal_states) if goal['task_id'] == 9)
        self.assertEqual(goal['schema_version'], 1)
        self.assertEqual(goal['segment_id'], 1)
        self.assertEqual(goal['terminal_pose']['frame_id'], 'odom')
        self.assertEqual(goal['terminal_pose']['position'], [10.0, 3.0, 0.0])
        self.assertFalse(goal['final_approach'])

        for mode in (3, 9, None):
            self.health_mode = mode
            self.wait_for_path([], route, stopped, min_delay=0.55 if mode is None else 0.15)
            self.health_mode = 1
            self.wait_for_path(None, route, stopped, min_delay=0.18)
            self.wait_for_path([], route, moving)

        self.reset.publish(Header(stamp=self.node.get_clock().now().to_msg()))
        self.wait_for_path(None, route, stopped, min_delay=0.2)
        self.wait_for_path([], route, moving)

        self.allow_motion = False
        self.wait_for_path([], route, stopped, min_delay=0.2)
        self.allow_motion = True
        self.wait_for_path([], route, moving)
        self.wait_for_path([], route, stopped, at_goal=True, min_delay=0.2)
        self.assertEqual(self.states[-1], 2)
        self.assertTrue(self.goal_states[-1]['final_approach'])
        self.assertEqual(self.goal_states[-1]['terminal_pose']['position'], [10.0, 4.0, 0.0])
        self.assertFalse(self.blocks)

        self.configure_segment(2, route)
        self.set_policy('stop')
        obstacle = obstacle_cluster(1.45, 0.0)
        self.wait_for_path([], route, moving)
        self.wait_for_path(obstacle, route, stopped, min_delay=0.2)
        self.wait_for_path([], route, moving)
        self.wait_for_path(obstacle_cluster(3.48, 0.0), route, stopped, min_delay=0.2)
        self.assertFalse(self.blocks)

        self.configure_segment(3, route)
        self.set_policy('avoid')
        detour = self.wait_for_path(obstacle, route, lambda path: moving(path) and
                                    max(abs(p.pose.position.y) for p in path.poses) > 0.235)
        self.assert_footprint_clear(detour, 1.45)

        recovery = []

        def clear(request, response):
            recovery.append(('clear', request.data))
            response.success = True
            return response

        def abort(request, response):
            recovery.append(('abort', request.task_id))
            response.success = True
            return response

        self.node.create_service(SetBool, '/clear_local', clear)
        self.node.create_service(NavigationTask, '/multi_map_nav/abort_navigation', abort)
        self.wait_for_path(obstacle_cluster(0.35, 0.0), route,
                           lambda path: stopped(path) and ('abort', 9) in recovery)
        self.assertEqual(recovery, [('clear', True), ('abort', 9)])
        self.assertEqual(self.states[-1], 2)
        self.assertEqual(self.blocks[-1].message, 'no_path')
        self.assertEqual(self.blocks[-1].level, DiagnosticStatus.WARN)
        self.assertEqual(self.replans[-1].name, 'local_planner_replanning')
        self.assertEqual(self.replans[-1].message, 'blocked')
        self.assertEqual({field.key: field.value for field in self.replans[-1].values},
                         {'task_id': '9', 'segment_id': '3', 'revision': '0',
                          'session_id': '', 'observation_stamp_ns': '0'})

        self.configure_segment(4, route)
        fields = [
            Parameter(name='task_id', value=ParameterValue(
                type=ParameterType.PARAMETER_INTEGER, integer_value=9)),
            Parameter(name='segment_id', value=ParameterValue(
                type=ParameterType.PARAMETER_INTEGER, integer_value=4)),
            Parameter(name='session_id', value=ParameterValue(
                type=ParameterType.PARAMETER_STRING, string_value='event-contract')),
            *[Parameter(name=name, value=ParameterValue(
                type=ParameterType.PARAMETER_DOUBLE, double_value=value))
              for name, value in [('wait_timeout', 4.0), ('deviation_distance', 1.0),
                                  ('deviation_confirm_time', 0.2)]],
        ]
        blockage_confirm = Parameter(name='blockage_confirm_sec', value=ParameterValue(
            type=ParameterType.PARAMETER_DOUBLE, double_value=2.0))
        periodic = Parameter(name='periodic', value=ParameterValue(
            type=ParameterType.PARAMETER_BOOL, bool_value=True))
        nonperiodic = Parameter(name='periodic', value=ParameterValue(
            type=ParameterType.PARAMETER_BOOL, bool_value=False))
        max_wait = Parameter(name='blockage_max_wait_sec', value=ParameterValue(
            type=ParameterType.PARAMETER_DOUBLE, double_value=15.0))
        short_wait = Parameter(name='blockage_max_wait_sec', value=ParameterValue(
            type=ParameterType.PARAMETER_DOUBLE, double_value=1.5))
        for extra_fields, rejection_reason in (
            ([], None),
            ([blockage_confirm, periodic], None),
            ([blockage_confirm, periodic, short_wait], 'invalid blockage confirmation budget'),
            ([periodic, max_wait], 'invalid event configuration fields'),
            ([blockage_confirm], 'invalid event configuration fields'),
            ([blockage_confirm, nonperiodic, max_wait], None),
        ):
            with self.subTest(extra_fields=[field.name for field in extra_fields]):
                response = self.call(SetParameters, '/local_planner/enable_event_replanning',
                                     SetParameters.Request(parameters=fields + extra_fields))
                result = response.results[0]
                self.assertEqual(result.successful, rejection_reason is None, result.reason)
                if rejection_reason is not None:
                    self.assertEqual(result.reason, rejection_reason)
        self.wait_for_path([], route, stopped, min_delay=0.2)

        def event(revision_route, blockage_stamp=0, segment=4):
            stamp = revision_route.header.stamp
            lease = DiagnosticStatus(name='event_replanning', message='tracking')
            lease.values = [KeyValue(key=key, value=value) for key, value in {
                'task_id': '9', 'segment_id': str(segment), 'session_id': 'event-contract',
                'revision': str(stamp.sec * 10**9 + stamp.nanosec),
                'blockage_stamp_ns': str(blockage_stamp),
            }.items()]
            return revision_route, lease

        first_event = event(self.make_path([(10.0, 0.0), (10.0, 4.0)]))
        self.wait_for_path([], route, moving, event=first_event)
        evidence = obstacle_cluster(1.2, 0.0)
        points = obstacle_cluster(0.2, 0.0) + evidence
        self.wait_for_path(points, route, stopped, min_delay=0.4, event=first_event)
        self.assertEqual(len(self.replans), 1)
        self.assertFalse(self.blockage_clouds)
        self.wait_for_path([], route, moving, event=first_event)
        self.wait_for_path(points, route,
                           lambda path: stopped(path) and len(self.replans) > 1,
                           min_delay=2.0, event=first_event)
        self.wait_for_path([], route, stopped, min_delay=0.25, event=first_event)
        request = {field.key: field.value for field in self.replans[-1].values}
        observation_stamp = int(request['observation_stamp_ns'])
        self.assertGreater(observation_stamp, 0)
        self.assertIn(observation_stamp, self.terrain_stamps)
        self.assertEqual(self.replans[-1].message, 'blocked')
        self.assertTrue(self.blockage_clouds)
        for cloud in self.blockage_clouds:
            self.assertEqual(cloud.header.stamp.sec * 10**9 + cloud.header.stamp.nanosec,
                             observation_stamp)
            self.assertEqual(cloud.header.frame_id, 'horizon')
            self.assertEqual([field.name for field in cloud.fields],
                             ['x', 'y', 'z', 'intensity', 'blockage_path_yaw'])
            for sent, source in zip(struct.iter_unpack('<fffff', cloud.data), evidence, strict=True):
                for actual, original in zip(sent, (*source, 0.0)):
                    self.assertAlmostEqual(actual, original, places=5)

        replacement = self.make_path([(10.0, 0.0), (10.0, 4.0)])
        self.wait_for_path([], route, stopped, min_delay=0.25, event=event(replacement))
        next_event = event(replacement, observation_stamp)
        self.wait_for_path([], route, moving, event=next_event)
        self.forward_offset = 0.30
        self.wait_for_path([], route, lambda path: moving(path) and self.replans[-1].message == 'progress',
                           event=next_event)
        response = self.call(NavigationTask, '/local_planner/quiesce',
                             NavigationTask.Request(task_id=9))
        self.assertTrue(response.success, response.message)
        self.wait_for_path([], route, stopped, min_delay=0.2, event=next_event)

        self.configure_segment(5, route)
        fields[1].value.integer_value = 5
        bounded_wait = Parameter(name='blockage_max_wait_sec', value=ParameterValue(
            type=ParameterType.PARAMETER_DOUBLE, double_value=2.5))
        response = self.call(SetParameters, '/local_planner/enable_event_replanning',
                             SetParameters.Request(parameters=[*fields, blockage_confirm,
                                                               nonperiodic, bounded_wait]))
        self.assertTrue(response.results[0].successful, response.results[0].reason)
        bounded_event = event(self.make_path([(10.0, 0.0), (10.0, 4.0)]), segment=5)
        self.wait_for_path([], route, moving, event=bounded_event)
        recovery.clear()
        self.replans.clear()
        self.blockage_clouds.clear()
        start_overlap = obstacle_cluster(0.2, 0.0)
        self.wait_for_path(start_overlap, route, stopped, min_delay=1.1, event=bounded_event)
        self.wait_for_path([], route, moving, min_delay=0.3, event=bounded_event)
        before_second_stop = time.monotonic()
        self.wait_for_path(start_overlap, route, lambda path: stopped(path) and ('abort', 9) in recovery,
                           event=bounded_event)
        self.assertLess(time.monotonic() - before_second_stop, 3.1)
        self.assertFalse(self.replans)
        self.assertFalse(self.blockage_clouds)


@launch_testing.post_shutdown_test()
class TestPlanningLatency(unittest.TestCase):
    def test_record_planning_time(self, proc_output, planner):
        output = b''.join(item.text for item in proc_output[planner]).decode(errors='replace')
        milliseconds = [
            float(duration) for duration, count in
            re.findall(r'Planning cycle ([\d.]+) ms \((\d+) poses\)', output)
            if int(count) > 0
        ]
        self.assertGreater(len(milliseconds), 2)
        print(f'Planning latency for {len(milliseconds)} successful cycles: '
              f'median {statistics.median(milliseconds):.2f} ms, '
              f'max {max(milliseconds):.2f} ms', flush=True)
