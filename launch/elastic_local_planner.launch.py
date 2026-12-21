# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def launch_nodes(context):
    params_file = LaunchConfiguration('params_file').perform(context)
    config = Path(params_file or LaunchConfiguration('config').perform(context))
    if not config.is_absolute():
        config = Path(get_package_share_directory('elastic_local_planner')) / 'config' / config
    sim_time = {
        'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool),
    }
    nodes = [Node(
        package='elastic_local_planner', executable='elastic_local_planner_node',
        name='elastic_local_planner_node', output='screen',
        parameters=[str(config), sim_time],
    )]
    if IfCondition(LaunchConfiguration('with_follower')).evaluate(context):
        config_dir = Path(get_package_share_directory('local_planner')) / 'config'
        follower_config = Path(LaunchConfiguration('follower_config').perform(context))
        if not follower_config.is_absolute():
            follower_config = config_dir / follower_config
        safety_file = config_dir / 'navigation_safety.yaml'
        safety_parameters = [str(safety_file)] if safety_file.is_file() else []
        nodes.extend([
            Node(
                package='local_planner', executable='cmd_vel_guard', name='cmd_vel_guard',
                output='screen',
                parameters=[*safety_parameters, str(config), str(follower_config), sim_time],
            ),
            Node(
                package='local_planner', executable='pathFollower', name='pathFollower',
                output='screen', parameters=[str(follower_config), sim_time],
            ),
        ])
    nodes.append(Node(
        package='rviz2', executable='rviz2', name='rviz2',
        condition=IfCondition(LaunchConfiguration('start_rviz')),
        parameters=[sim_time],
    ))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value='elastic_local_planner.yaml'),
        DeclareLaunchArgument('params_file', default_value=''),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('start_rviz', default_value='false'),
        DeclareLaunchArgument('follower_config', default_value='d1m_turn_feasible.yaml'),
        DeclareLaunchArgument('obstacle_snapshot_enabled', default_value='false'),
        DeclareLaunchArgument('with_follower', default_value='true'),
        OpaqueFunction(function=launch_nodes),
    ])
