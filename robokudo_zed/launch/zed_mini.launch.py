"""
Start the ZED ROS 2 driver for a ZED Mini, publishing what RoboKudo's ZED preset reads.
"""

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    """
    :return: The launch description of the camera driver.
    """
    return LaunchDescription(
        [
            IncludeLaunchDescription(
                PathJoinSubstitution(
                    [FindPackageShare("zed_wrapper"), "launch", "zed_camera.launch.py"]
                ),
                launch_arguments={
                    "camera_model": "zedm",
                    # Prefix of the topics and frames in RoboKudo's ZED preset.
                    "camera_name": "zed",
                    "ros_params_override_path": PathJoinSubstitution(
                        [FindPackageShare("robokudo_zed"), "config", "zed_mini.yaml"]
                    ),
                }.items(),
            )
        ]
    )
