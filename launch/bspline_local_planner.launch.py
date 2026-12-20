# SPDX-License-Identifier: Apache-2.0
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    default_params = PathJoinSubstitution([
        FindPackageShare('bspline_local_planner'),
        'config',
        'bspline_local_planner.yaml',
    ])
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_params),
        Node(
            package='bspline_local_planner',
            executable='bspline_local_planner_node',
            parameters=[LaunchConfiguration('params_file')],
            output='screen',
        ),
    ])
