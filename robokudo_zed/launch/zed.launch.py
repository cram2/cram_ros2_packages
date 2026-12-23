"""
Start the ZED ROS 2 driver for a ZED camera, publishing what RoboKudo's ZED preset reads.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    """
    :return: The launch description of the camera driver.
    """
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "camera_model",
                default_value="zedm",
                description="Model of the connected camera, such as zedm (ZED Mini) or zed2i.",
            ),
            IncludeLaunchDescription(
                PathJoinSubstitution(
                    [FindPackageShare("zed_wrapper"), "launch", "zed_camera.launch.py"]
                ),
                launch_arguments={
                    "camera_model": LaunchConfiguration("camera_model"),
                    # Prefix of the topics and frames in RoboKudo's ZED preset.
                    "camera_name": "zed",
                    "ros_params_override_path": PathJoinSubstitution(
                        [FindPackageShare("robokudo_zed"), "config", "zed.yaml"]
                    ),
                }.items(),
            ),
        ]
    )
