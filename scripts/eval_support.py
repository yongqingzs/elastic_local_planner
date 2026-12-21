# SPDX-License-Identifier: Apache-2.0
"""ROS I/O and subprocess lifecycle shared by the planner evaluators."""

from contextlib import ExitStack
from pathlib import Path
import os
import random
import re
import subprocess
import time

import numpy as np
import rclpy
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from builtin_interfaces.msg import Time
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from nav_msgs.msg import Odometry, Path as NavPath
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Header

PACKAGE = 'elastic_local_planner'
NS = 10**9
ARTIFACTS = Path(__file__).resolve().parents[3] / 'analysis/elastic_local_planner_eval'


def stamp(ns):
    sec, nanosec = divmod(ns, NS)
    return Time(sec=sec, nanosec=nanosec)


def nanoseconds(value):
    return value.sec * NS + value.nanosec


def planner_command(config, *parameters, debug=False):
    prefix = Path(get_package_prefix(PACKAGE))
    config = config or Path(get_package_share_directory(PACKAGE)) / 'config/elastic_local_planner.yaml'
    command = [str(prefix / 'lib' / PACKAGE / 'elastic_local_planner_node'),
               '--ros-args', '--params-file', str(config), '-p', 'use_sim_time:=true']
    for parameter in parameters:
        command.extend(('-p', parameter))
    if debug:
        command.extend(('--log-level', 'elastic_local_planner_node:=debug'))
    return command


def stop_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


class Harness(ExitStack):
    def __init__(self, name, commands, log, domain=None):
        super().__init__()
        self.name = name
        self.commands = commands
        self.log = log
        self.domain = domain if domain is not None else random.SystemRandom().randint(100, 229)

    def __enter__(self):
        try:
            return self.start()
        except BaseException:
            self.close()
            raise

    def start(self):
        os.environ['ROS_DOMAIN_ID'] = str(self.domain)
        os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
        os.environ.pop('ROS_STATIC_PEERS', None)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        output = self.enter_context(self.log.open('w'))
        self.processes = []
        for command in self.commands:
            process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
            self.callback(stop_process, process)
            self.processes.append(process)
        context = Context()
        rclpy.init(args=[], context=context, domain_id=self.domain)
        self.callback(context.try_shutdown)
        self.node = rclpy.create_node(self.name, context=context)
        self.callback(self.node.destroy_node)
        self.executor = SingleThreadedExecutor(context=context)
        self.callback(self.executor.shutdown)
        self.executor.add_node(self.node)
        self.clock = self.node.create_publisher(Clock, '/clock', qos_profile_sensor_data)
        self.odom = self.node.create_publisher(Odometry, '/odometry_horizon', qos_profile_sensor_data)
        self.terrain = self.node.create_publisher(PointCloud2, '/terrain_map', qos_profile_sensor_data)
        self.plan = self.node.create_publisher(NavPath, '/plan', 5)
        self.health = self.node.create_publisher(DiagnosticArray, '/localization_health', 5)
        return self

    def spin_until(self, deadline):
        while (remaining := deadline - time.monotonic()) > 0:
            self.executor.spin_once(timeout_sec=remaining)
        for process in self.processes:
            if process.poll() is not None:
                raise RuntimeError(f'{process.args[0]} exited with {process.returncode}. See {self.log}')

    def wait(self, predicate, description, tick=None):
        deadline = time.monotonic() + 10
        while not predicate():
            if time.monotonic() >= deadline:
                raise RuntimeError(f'Timed out waiting for {description}. See {self.log}')
            if tick:
                tick()
            self.spin_until(time.monotonic() + 0.05)

    def wait_for_planner(self):
        self.wait(lambda: all(pub.get_subscription_count() for pub in
                              (self.clock, self.odom, self.terrain, self.plan, self.health)),
                  'planner input subscriptions')

    def set_time(self, value):
        self.clock.publish(Clock(clock=value))

    def publish_health(self, header, sequence):
        fields = {'schema_version': '1', 'mode': '1', 'source_instance': self.name,
                  'sequence': str(sequence), 'state_id': '1', 'reason': 'evaluation'}
        status = DiagnosticStatus(name='localization/navigation_health', values=[
            KeyValue(key=key, value=value) for key, value in fields.items()])
        self.health.publish(DiagnosticArray(header=Header(stamp=header.stamp,
                                                          frame_id=header.frame_id),
                                            status=[status]))


def latency(log):
    values = [float(value) for value in re.findall(r'Planning cycle ([\d.]+) ms', log.read_text())]
    return {'samples': len(values), 'median_ms': float(np.median(values)) if values else None,
            'p95_ms': float(np.percentile(values, 95)) if values else None,
            'max_ms': max(values) if values else None}
