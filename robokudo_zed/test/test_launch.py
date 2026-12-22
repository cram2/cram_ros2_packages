"""
Tests that the ZED driver is started with the settings RoboKudo needs.
"""

from pathlib import Path

import pytest
import yaml
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions

PACKAGE_DIRECTORY = Path(__file__).parent.parent


def driver_arguments(context: LaunchContext) -> dict[str, str]:
    """
    :param context: The launch arguments given by the user.
    :return: The camera arguments the driver's own launch file is included with.
    """
    source = PythonLaunchDescriptionSource(
        str(PACKAGE_DIRECTORY / "launch" / "zed.launch.py")
    )
    arguments = {}
    for entity in source.get_launch_description(context).entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.execute(context)
        if isinstance(entity, IncludeLaunchDescription):
            arguments = dict(entity.launch_arguments)
    return {
        name: perform_substitutions(
            context, normalize_to_list_of_substitutions(arguments[name])
        )
        for name in ("camera_model", "camera_name")
    }


def test_driver_is_started_for_a_zed_mini_by_default() -> None:
    assert driver_arguments(LaunchContext())["camera_model"] == "zedm"


@pytest.mark.parametrize("camera_model", ["zedm", "zed2i"])
def test_every_camera_model_is_named_like_the_robokudo_preset(
    camera_model: str,
) -> None:
    context = LaunchContext()
    context.launch_configurations["camera_model"] = camera_model

    assert driver_arguments(context) == {
        "camera_model": camera_model,
        "camera_name": "zed",
    }


def test_driver_publishes_the_left_image_and_metric_depth() -> None:
    settings = yaml.safe_load((PACKAGE_DIRECTORY / "config" / "zed.yaml").read_text())[
        "/**"
    ]["ros__parameters"]

    assert settings["video"]["publish_left_right"] is True
    assert settings["depth"]["openni_depth_mode"] is False
