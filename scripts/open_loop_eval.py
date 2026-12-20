#!/usr/bin/python3
# SPDX-License-Identifier: Apache-2.0
"""Replay selected ROS bag inputs at their recorded cadence and check local paths."""

import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path
import time

import numpy as np
import rosbag2_py
import yaml
from nav_msgs.msg import Path as NavPath
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import read_points

from closed_loop_eval import Box, DT, Robot, make_plan, publish_inputs
from eval_support import ARTIFACTS, Harness, NS, latency, nanoseconds, planner_command, stamp

REQUIRED = {'/odometry_horizon', '/terrain_map', '/plan'}
RECORDED_FRAMES = {'/tf', '/tf_static'}


def quaternion(message):
    return Rotation.from_quat([message.x, message.y, message.z, message.w])


class RecordedFrames:
    """Resolve bag frame data for replay without publishing transform messages."""

    def __init__(self):
        self.edges = {}

    def update(self, message):
        for value in message.transforms:
            parent, child = value.header.frame_id, value.child_frame_id
            rotation = quaternion(value.transform.rotation)
            t = value.transform.translation
            translation = np.array([t.x, t.y, t.z])
            self.edges[child, parent] = rotation, translation
            inverse = rotation.inv()
            self.edges[parent, child] = inverse, -inverse.apply(translation)

    def lookup(self, source, target):
        queue = [(source, Rotation.identity(), np.zeros(3))]
        seen = {source}
        for frame, rotation, translation in queue:
            if frame == target:
                return rotation, translation
            for (origin, neighbor), (edge, offset) in self.edges.items():
                if origin == frame and neighbor not in seen:
                    seen.add(neighbor)
                    queue.append((neighbor, edge * rotation, edge.apply(translation) + offset))
        raise ValueError(f'No recorded transform from {source} to {target}')

    def convert(self, plan, target):
        source = plan.header.frame_id or target
        transforms = {}
        for pose in plan.poses:
            frame = pose.header.frame_id or source
            if frame not in transforms:
                transforms[frame] = self.lookup(frame, target)
            rotation, offset = transforms[frame]
            point = pose.pose.position
            point.x, point.y, point.z = map(float, rotation.apply([point.x, point.y, point.z]) + offset)
            q = pose.pose.orientation
            q.x, q.y, q.z, q.w = map(float, (rotation * quaternion(q)).as_quat())
            pose.header.frame_id = target
        plan.header.frame_id = target


class PathChecks:
    def __init__(self, harness, radius):
        self.harness = harness
        self.radius = radius
        self.paths = []
        self.crops = {}
        self.odom_times = []
        self.odom_rotations = []
        harness.node.create_subscription(NavPath, '/local_path', self.paths.append, 10)
        harness.node.create_subscription(PointCloud2, '/planner_cloud_crop', self.on_crop,
                                         qos_profile_sensor_data)

    def observe_odom(self, recorded_ns, odom):
        self.odom_times.append(recorded_ns)
        self.odom_rotations.append(quaternion(odom.pose.pose.orientation))

    def on_crop(self, cloud):
        # The debug cloud is expressed in the full body frame. The path is planar.
        points = read_points(cloud, field_names=('x', 'y', 'z'), skip_nans=True)
        xyz = np.column_stack([points[axis] for axis in ('x', 'y', 'z')])
        ns = nanoseconds(cloud.header.stamp)
        index = bisect_right(self.odom_times, ns) - 1
        if len(xyz) and index >= 0:
            rotation = self.odom_rotations[index]
            heading = rotation.apply([1, 0, 0])
            yaw = math.atan2(heading[1], heading[0])
            xyz = (Rotation.from_rotvec([0, 0, -yaw]) * rotation).apply(xyz)
        self.crops[ns] = xyz[:, :2]

    @staticmethod
    def clearance(path, points):
        if not len(points):
            return math.inf
        # Include the connector from the robot position and test whole segments.
        starts = np.vstack((np.zeros((1, 2)), path[:-1]))
        segments = path - starts
        denominator = np.maximum(np.einsum('ij,ij->i', segments, segments), 1e-16)
        minimum = math.inf
        for chunk in np.array_split(points, max(1, math.ceil(len(points) / 512))):
            offsets = chunk[:, None] - starts
            t = np.clip(np.einsum('ijk,jk->ij', offsets, segments) / denominator, 0, 1)
            minimum = min(minimum, float(np.linalg.norm(
                offsets - t[..., None] * segments, axis=2).min()))
        return minimum

    def summary(self, body_frame):
        checked = collisions = empty = valid = invalid = blocked = 0
        minimum = math.inf
        for path in self.paths:
            ns = nanoseconds(path.header.stamp)
            points = self.crops.get(ns)
            if not path.poses:
                empty += 1
                if points is not None and len(points):
                    blocked += np.linalg.norm(points, axis=1).min() <= self.radius
                continue
            xy = np.array([(p.pose.position.x, p.pose.position.y) for p in path.poses])
            geometry = [component for p in path.poses for component in
                        (p.pose.position.z, p.pose.orientation.x, p.pose.orientation.y,
                         p.pose.orientation.z, p.pose.orientation.w)]
            if (path.header.frame_id != body_frame or
                    any(p.header.frame_id != body_frame for p in path.poses) or
                    not np.isfinite(xy).all() or not np.isfinite(geometry).all()):
                invalid += 1
                continue
            valid += 1
            if points is not None:
                checked += 1
                distance = self.clearance(xy, points)
                minimum = min(minimum, distance)
                collisions += distance <= self.radius
        total = len(self.paths)
        return {
            'frames_evaluated': total, 'valid_nonempty': valid, 'invalid': invalid,
            'valid_nonempty_ratio': valid / total if total else None, 'empty_paths': empty,
            'empty_with_obstacle_in_start_footprint': int(blocked), 'collision_checked': checked,
            'path_collisions': collisions, 'footprint_radius_m': self.radius,
            'min_centerline_to_obstacle_m': minimum if math.isfinite(minimum) else None,
        }


def replay(args, harness, checks):
    bag = args.bag.resolve()
    metadata = yaml.safe_load((bag / 'metadata.yaml').read_text())['rosbag2_bagfile_information']
    start = metadata['starting_time']['nanoseconds_since_epoch'] + round(args.start * NS)
    end = start + round(args.duration * NS) if args.duration else math.inf
    publishers = {'/odometry_horizon': harness.odom, '/terrain_map': harness.terrain,
                  '/plan': harness.plan, '/localization_health': harness.health}
    topics = publishers.keys() | RECORDED_FRAMES
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id=metadata['storage_identifier']),
                rosbag2_py.ConverterOptions())
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()
             if t.name in topics}
    if missing := REQUIRED - types.keys():
        raise ValueError(f'Bag is missing {sorted(missing)}')
    reader.set_filter(rosbag2_py.StorageFilter(topics=sorted(types)))

    harness.wait_for_planner()
    harness.wait(lambda: harness.node.count_publishers('/planner_cloud_crop') > 0,
                 'planner obstacle snapshots')
    frames = RecordedFrames()
    latest_plan = None
    world_frame = None
    inputs = dict.fromkeys(publishers, 0)
    frame_conversions = set()
    active = False
    wall_start = time.monotonic()

    while reader.has_next():
        topic, data, recorded_ns = reader.read_next()
        if recorded_ns > end:
            break
        if topic in RECORDED_FRAMES:
            frames.update(deserialize_message(data, types[topic]))
            continue
        if recorded_ns < start:
            if topic == '/plan':
                latest_plan = data
            continue

        deadline = wall_start + (recorded_ns - start) / NS
        harness.spin_until(deadline)
        harness.set_time(stamp(recorded_ns))
        harness.spin_until(time.monotonic() + (0.003 if not active else 0.001))
        active = True
        message = deserialize_message(data, types[topic])
        if topic in ('/odometry_horizon', '/terrain_map'):
            message.header.stamp = stamp(nanoseconds(message.header.stamp) +
                                         round(args.sensor_lag_compensation * NS))
        if topic == '/odometry_horizon':
            world_frame = message.header.frame_id
            checks.observe_odom(recorded_ns, message)
        if topic == '/plan':
            latest_plan = data
        else:
            publishers[topic].publish(message)
            inputs[topic] += 1
        if latest_plan is not None and world_frame:
            plan = deserialize_message(latest_plan, types['/plan'])
            frame_conversions.add((plan.header.frame_id, world_frame))
            frames.convert(plan, world_frame)
            harness.plan.publish(plan)
            inputs['/plan'] += 1
            latest_plan = None

    harness.spin_until(time.monotonic() + 0.02)
    if not all(inputs[t] for t in REQUIRED):
        raise ValueError(f'Replay window did not publish all required inputs. Counts {inputs}')
    return {'bag': str(bag), 'start_s': args.start, 'duration_s': args.duration,
            'sensor_lag_compensation_s': args.sensor_lag_compensation,
            'published_inputs': inputs, 'plan_frame_conversions': sorted(frame_conversions)}


def blocked_probe(config, log):
    wall = Box(1.3, 0.0, 0.4, 10.0)
    robot = Robot(0.0, 0.0, 0.0)
    plan = make_plan(((0, 0), (4, 0)))
    with Harness('blocked_probe', [planner_command(config)], log) as harness:
        paths = []
        harness.node.create_subscription(NavPath, '/local_path', paths.append, 10)
        harness.wait_for_planner()
        phases = {}
        sequence = 0
        for phase, obstacles in [('clear', ()), ('blocked', (wall,)), ('cleared', ())]:
            first = sequence
            for _ in range(30):
                sequence += 1
                started = time.monotonic()
                publish_inputs(harness, robot, plan if sequence == 1 else None, obstacles, sequence)
                harness.spin_until(started + DT)
            # Leave three planner periods for transport and replacement of the terrain.
            settled = [p for p in paths if NS + round((first * DT + 0.3) * NS) <=
                       nanoseconds(p.header.stamp) <= NS + round(sequence * DT * NS)]
            phases[phase] = {'frames': len(settled), 'empty': sum(not p.poses for p in settled)}
        passed = all(v['frames'] > 0 for v in phases.values()) and all(
            (v['empty'] == v['frames'] if phase == 'blocked' else v['empty'] == 0)
            for phase, v in phases.items())
        return {'passed': passed, 'phases': phases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path)
    parser.add_argument('--start', type=float, default=0.0, help='seconds from the start of the bag')
    parser.add_argument('--duration', type=float, help='replay window in seconds')
    parser.add_argument('--sensor-lag-compensation', type=float, default=0.0,
                        help='advance both odometry and terrain stamps by this many seconds')
    parser.add_argument('--config', type=Path, help='override installed planner YAML')
    parser.add_argument('--output-dir', type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    if (not math.isfinite(args.start) or args.start < 0 or
            (args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0)) or
            not math.isfinite(args.sensor_lag_compensation) or args.sensor_lag_compensation < 0):
        parser.error('choose a nonnegative start and lag compensation and a positive duration')

    from ament_index_python.packages import get_package_share_directory
    config = args.config or Path(get_package_share_directory('bspline_local_planner')) / (
        'config/bspline_local_planner.yaml')
    params = yaml.safe_load(config.read_text())['bspline_local_planner_node']['ros__parameters']
    name = args.bag.resolve().name
    if name == 'bag':
        name = args.bag.resolve().parent.name
    log = args.output_dir / f'open_{name}.log'
    overrides = ['publish_cloud_crop:=true']
    bag_info = yaml.safe_load((args.bag / 'metadata.yaml').read_text())['rosbag2_bagfile_information']
    health_recorded = any(entry['topic_metadata']['name'] == '/localization_health' and
                          entry['message_count'] for entry in bag_info['topics_with_message_count'])
    if not health_recorded:
        overrides.append('localization_health_enabled:=false')
    with Harness('open_loop_eval', [planner_command(config, *overrides, debug=True)], log) as harness:
        checks = PathChecks(harness, params['inflation_radius'])
        result = replay(args, harness, checks)
        result.update(checks.summary(params['body_frame_id']))
    result['health_recorded'] = bool(health_recorded)
    result['planning_latency'] = latency(log)
    result['blocked_probe'] = blocked_probe(config, args.output_dir / f'blocked_{name}.log')
    report = json.dumps(result, indent=2) + '\n'
    (args.output_dir / f'open_{name}.json').write_text(report)
    print(report, end='')
    return 0 if (result['valid_nonempty'] and result['collision_checked'] == result['valid_nonempty'] and
                 not (result['path_collisions'] or result['invalid']) and
                 result['blocked_probe']['passed']) else 1


if __name__ == '__main__':
    raise SystemExit(main())
