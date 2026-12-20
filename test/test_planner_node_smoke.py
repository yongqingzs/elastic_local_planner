# SPDX-License-Identifier: Apache-2.0
from collections import deque
import math
from pathlib import Path as FilePath
import re
import statistics
import struct
import time
import unittest

from ament_index_python.packages import get_package_share_directory
from diagnostic_msgs.msg import DiagnosticStatus, KeyValue
from geometry_msgs.msg import PointStamped, PoseStamped
from launch import LaunchDescription
from launch_testing.actions import ReadyToTest
import launch_testing
from launch_ros.actions import Node
from nav_msgs.msg import Odometry, Path
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField


def generate_test_description():
    params = FilePath(get_package_share_directory('bspline_local_planner'))
    planner = Node(
        package='bspline_local_planner',
        executable='bspline_local_planner_node',
        parameters=[str(params / 'config' / 'bspline_local_planner.yaml')],
        arguments=['--ros-args', '--log-level', 'bspline_local_planner_node:=debug'],
        output='screen',
    )
    return LaunchDescription([planner, ReadyToTest()]), {'planner': planner}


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
        self.paths = deque(maxlen=32)
        self.goals = deque(maxlen=32)
        self.body_goals = deque(maxlen=32)
        self.path_sub = self.node.create_subscription(Path, '/local_path', lambda path: self.paths.append(path), 5)
        self.goal_sub = self.node.create_subscription(
            PointStamped, '/local_goal', lambda goal: self.goals.append(goal), sensor)
        self.body_goal_sub = self.node.create_subscription(
            PointStamped, '/local_goal_body', lambda goal: self.body_goals.append(goal), sensor)

    def publish_inputs(self, points, at_goal=False):
        stamp = self.node.get_clock().now().to_msg()
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'horizon'
        odom.pose.pose.position.x = 10.0
        odom.pose.pose.position.y = 4.0 if at_goal else 0.0
        odom.pose.pose.orientation.z = math.sqrt(0.5)
        odom.pose.pose.orientation.w = math.sqrt(0.5)
        self.odom.publish(odom)
        if points is None:
            return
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
        self.terrain.publish(cloud)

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

    def test_inputs_detour_and_safe_stop(self):
        route = self.make_path([(10.0, 0.0), (10.0, 4.0)])
        clear = [(1.45, 0.0, 0.0, 0.8)]
        moving = lambda path: len(path.poses) > 2
        stopped = lambda path: not path.poses

        straight = self.wait_for_path(clear, route, moving)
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
            'bspline_local_planner_node', '/'))
        self.assertFalse({'/tf', '/tf_static'} & subscriptions.keys())
        self.assertTrue({
            '/odometry_horizon', '/terrain_map', '/plan',
            '/multi_map_nav/event_plan', '/multi_map_nav/event_path_lease',
        } <= subscriptions.keys())

        obstacle = [(1.45, 0.0, 0.0, 0.05)]
        detour = self.wait_for_path(obstacle, route, lambda path: moving(path) and
                                    max(abs(p.pose.position.y) for p in path.poses) > 0.55)
        for pose in detour.poses:
            point = pose.pose.position
            self.assertGreater(math.hypot(point.x - 1.45, point.y), 0.55)
            self.assertEqual(pose.header, detour.header)
        self.wait_for_path([(3.0, 0.0, 0.0, 0.05)], route, stopped, min_delay=0.25)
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
        self.wait_for_path(None, route, stopped, min_delay=0.3)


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
