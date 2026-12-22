"""
Tests that the ZED driver is started with the settings RoboKudo needs.
"""

from pathlib import Path

import pytest
import yaml
from launch import LaunchContext
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource

PACKAGE_DIRECTORY = Path(__file__).parent.parent


@pytest.fixture
def driver_launch() -> IncludeLaunchDescription:
    """
    The inclusion of the driver's own launch file.
    """
    source = PythonLaunchDescriptionSource(
        str(PACKAGE_DIRECTORY / "launch" / "zed_mini.launch.py")
    )
    [include] = source.get_launch_description(LaunchContext()).entities
    return include


def test_driver_is_started_for_a_zed_mini_named_like_the_robokudo_preset(
    driver_launch: IncludeLaunchDescription,
) -> None:
    arguments = dict(driver_launch.launch_arguments)

    assert arguments["camera_model"] == "zedm"
    assert arguments["camera_name"] == "zed"


def test_driver_publishes_the_left_image_and_metric_depth() -> None:
    settings = yaml.safe_load(
        (PACKAGE_DIRECTORY / "config" / "zed_mini.yaml").read_text()
    )["/**"]["ros__parameters"]

    assert settings["video"]["publish_left_right"] is True
    assert settings["depth"]["openni_depth_mode"] is False
