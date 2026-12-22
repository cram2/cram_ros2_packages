"""
Start a ZED Mini and RoboKudo segmenting the objects on the table in front of it.
"""

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
)
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    """
    :return: The launch description of the camera driver and RoboKudo.
    """
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "analysis_engine",
                default_value="stereo_tabletop",
                description="RoboKudo analysis engine to run on the camera.",
            ),
            IncludeLaunchDescription(
                PathJoinSubstitution(
                    [FindPackageShare("robokudo_zed"), "launch", "zed_mini.launch.py"]
                )
            ),
            # Not a launch_ros Node: it appends --ros-args, which RoboKudo rejects.
            ExecuteProcess(
                cmd=[
                    "ros2",
                    "run",
                    "robokudo_ros",
                    "main",
                    ["_ae=", LaunchConfiguration("analysis_engine")],
                ],
                output="screen",
            ),
        ]
    )
