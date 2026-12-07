"""Launch isolated capture/publish processes and one batched depth pipeline."""

import os
import json
import subprocess
from typing import List

import yaml
from ament_index_python.packages import get_package_prefix
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

try:
    from core.config.config_mapper import map_tactile_cpu_affinity
except ImportError:
    map_tactile_cpu_affinity = None


def _list_to_affinity_string(cores: List[int]) -> str:
    if not cores:
        return ""
    sorted_cores = sorted(set(cores))
    parts = []
    start = end = sorted_cores[0]
    for core in sorted_cores[1:]:
        if core == end + 1:
            end = core
        else:
            parts.append(f"{start}-{end}" if start != end else str(start))
            start = end = core
    parts.append(f"{start}-{end}" if start != end else str(start))
    return ",".join(parts)


def _get_tactile_affinity(config_path: str | None = None) -> dict:
    if not config_path:
        return {}
    if map_tactile_cpu_affinity is None:
        raise RuntimeError(
            "config_path requires core.config.config_mapper.map_tactile_cpu_affinity"
        )
    configured = map_tactile_cpu_affinity(config_path)
    if not configured:
        raise RuntimeError(f"no tactile CPU affinity configured in {config_path}")
    return configured


def _sensor_config(sensors_root: str, serial: str) -> dict:
    path = os.path.join(sensors_root, serial, f"{serial}.yaml")
    try:
        with open(path) as stream:
            return yaml.safe_load(stream) or {}
    except (OSError, yaml.YAMLError):
        return {}


def _owned_serials(context) -> List[str]:
    sensors_root = LaunchConfiguration("sensors_root").perform(context)
    serials_argument = LaunchConfiguration("serials").perform(context)
    sensors = [
        value.strip() for value in serials_argument.split(",") if value.strip()
    ]
    if not sensors and os.path.isdir(sensors_root):
        for item in sorted(os.listdir(sensors_root)):
            config = os.path.join(sensors_root, item, f"{item}.yaml")
            if os.path.isfile(config):
                sensors.append(item)
    return sensors


def _serial_scoped_cleanup(serial: str) -> None:
    """Stop only processes and SHM files owned by this launch instance."""
    for pattern in (
        rf"camera_shm .*--serial {serial}( |$)",
        rf"raw_publisher .*serial.{serial}( |$)",
        rf"surface_publisher .*serial.{serial}( |$)",
        rf"force_publisher .*serial.{serial}( |$)",
    ):
        subprocess.run(
            ["pkill", "-2", "-f", pattern],
            check=False,
            timeout=3,
        )
    shm_names = [
        f"/dev/shm/tactile_{serial}{suffix}"
        for suffix in ("", "_surface")
    ]
    subprocess.run(
        ["rm", "-f", *shm_names],
        check=False,
        timeout=3,
    )


def launch_setup(context, *_args, **_kwargs):
    capture_mode = LaunchConfiguration("capture_mode").perform(context)
    if capture_mode not in {"real", "mock"}:
        raise RuntimeError("capture_mode must be 'real' or 'mock'")
    sensors = _owned_serials(context)
    if not sensors:
        raise RuntimeError("No registered DIGIT sensors found")
    if capture_mode == "mock":
        existing_shms = [
            path
            for serial in sensors
            for path in (
                f"/dev/shm/tactile_{serial}",
                f"/dev/shm/tactile_{serial}_surface",
            )
            if os.path.exists(path)
        ]
        if existing_shms:
            raise RuntimeError(
                "mock DIGIT capture refuses existing shared memory: "
                + ", ".join(existing_shms)
            )
    else:
        for serial in sensors:
            _serial_scoped_cleanup(serial)

    sensors_root = LaunchConfiguration("sensors_root").perform(context)
    model_device = LaunchConfiguration("model_device").perform(context)
    rate = float(LaunchConfiguration("rate").perform(context))
    depth_cutoff = float(LaunchConfiguration("depth_cutoff").perform(context))
    publish_raw = LaunchConfiguration("publish_raw").perform(context) == "true"
    publish_depth = (
        LaunchConfiguration("publish_depth").perform(context) == "true"
    )
    publish_pointcloud = (
        LaunchConfiguration("publish_pointcloud").perform(context) == "true"
    )
    publish_force = (
        LaunchConfiguration("publish_force").perform(context) == "true"
    )
    color_pointcloud_with_force = (
        LaunchConfiguration("color_pointcloud_with_force").perform(context)
        == "true"
    )
    models_root = LaunchConfiguration("models_root").perform(context)
    force_rate = float(LaunchConfiguration("force_rate").perform(context))
    point_sample_mm = float(
        LaunchConfiguration("point_sample_mm").perform(context)
    )
    calibration_topics = json.loads(
        LaunchConfiguration("calibration_topics").perform(context) or "{}"
    )
    shm_connect_timeout = float(
        LaunchConfiguration("shm_connect_timeout").perform(context)
    )
    capture_fps = LaunchConfiguration("capture_fps").perform(context).strip()
    config_path = LaunchConfiguration("config_path").perform(context).strip()
    affinity = _get_tactile_affinity(config_path or None)
    camera_cores = affinity.get("camera_shm", [])
    raw_cores = _list_to_affinity_string(
        affinity.get("raw_publisher", [])
    )
    pipeline_cores = _list_to_affinity_string(
        affinity.get("pipeline_node", [])
    )
    surface_cores = _list_to_affinity_string(
        affinity.get("surface_publisher", [])
    )
    pointcloud_cores = _list_to_affinity_string(
        affinity.get("pointcloud_publisher", [])
    )
    force_cores = _list_to_affinity_string(
        affinity.get("force_publisher", [])
    )
    camera_executable = os.path.join(
        get_package_prefix("digit_sdk"), "lib", "digit_sdk", "camera_shm"
    )
    nodes = []

    for index, serial in enumerate(sensors):
        camera_cmd = [camera_executable, "--serial", serial, "--sensors-root", sensors_root]
        if capture_mode == "mock":
            camera_cmd.append("--mock")
        if index < len(camera_cores):
            core = str(camera_cores[index])
            camera_cmd = ["taskset", "-c", core, *camera_cmd, "--cpu-affinity", core]
        # Unset capture_fps keeps each sensor's YAML framerate.
        if capture_fps:
            camera_cmd += ["--capture-fps", capture_fps]
        nodes.append(ExecuteProcess(
            cmd=camera_cmd,
            name=f"camera_{serial}",
            output="screen",
        ))

    if publish_depth or publish_pointcloud:
        nodes.append(Node(
            package="digit_sdk",
            executable="pipeline_node",
            prefix=f"taskset -c {pipeline_cores}" if pipeline_cores else None,
            name="pipeline_node",
            output="screen",
            parameters=[{
                "serials": sensors,
                "sensors_root": sensors_root,
                "model_device": model_device,
                "depth_cutoff": depth_cutoff,
                "rate": rate,
                "cpu_affinity": pipeline_cores,
            }],
        ))

    for serial in sensors:
        if publish_raw:
            nodes.append(Node(
                package="digit_sdk",
                executable="raw_publisher",
                prefix=f"taskset -c {raw_cores}" if raw_cores else None,
                name=f"raw_pub_{serial}",
                output="screen",
                parameters=[{
                    "serial": serial,
                    "rate": rate,
                    "cpu_affinity": raw_cores,
                }],
            ))

        config = _sensor_config(sensors_root, serial)
        force_enabled = (
            publish_force and (config.get("force") or {}).get("enable_force", False)
        )
        if force_enabled:
            nodes.append(Node(
                package="digit_sdk",
                executable="force_publisher",
                prefix=f"taskset -c {force_cores}" if force_cores else None,
                name=f"force_pub_{serial}",
                output="screen",
                parameters=[{
                    "serial": serial,
                    "sensors_root": sensors_root,
                    "models_root": models_root,
                    "model_device": model_device,
                    "rate": force_rate,
                    "shm_connect_timeout": shm_connect_timeout,
                    "cpu_affinity": force_cores,
                }],
            ))
        surface_outputs = []
        if publish_depth:
            surface_outputs.append(("depth", True, False))
        if publish_pointcloud:
            surface_outputs.append(("pointcloud", False, True))
        for suffix, enable_depth, enable_pointcloud in surface_outputs:
            output_cores = pointcloud_cores if enable_pointcloud else surface_cores
            nodes.append(Node(
                package="digit_sdk",
                executable="surface_publisher",
                prefix=f"taskset -c {output_cores}" if output_cores else None,
                name=f"surface_{suffix}_pub_{serial}",
                output="screen",
                parameters=[{
                    "serial": serial,
                    "rate": rate,
                    "cpu_affinity": output_cores,
                    "publish_depth": enable_depth,
                    "publish_pointcloud": enable_pointcloud,
                    "color_pointcloud_with_force": (
                        enable_pointcloud
                        and color_pointcloud_with_force
                        and force_enabled
                    ),
                    "shm_connect_timeout": shm_connect_timeout,
                    "ppmm": float(config.get("ppmm", 0.0)),
                    "calibration_topic": calibration_topics.get(
                        serial, f"tactile/{serial}/calibration"
                    ),
                    "point_sample_mm": point_sample_mm,
                }],
            ))

    return nodes


def generate_launch_description():
    launch_dir = os.path.dirname(os.path.abspath(__file__))
    source_path = os.path.abspath(os.path.join(launch_dir, "..", "..", "sensors"))
    installed_path = os.path.abspath(os.path.join(launch_dir, "..", "sensors"))
    default_root = source_path if os.path.exists(source_path) else installed_path
    source_models = os.path.abspath(os.path.join(launch_dir, "..", "..", "models"))
    installed_models = os.path.abspath(os.path.join(launch_dir, "..", "models"))
    workspace_models = os.path.abspath(os.path.join(os.getcwd(), "models"))
    default_models = (
        source_models if os.path.isdir(source_models)
        else installed_models if os.path.isdir(installed_models)
        else workspace_models if os.path.isdir(workspace_models) else ""
    )
    return LaunchDescription([
        DeclareLaunchArgument(
            "sensors_root",
            default_value=default_root,
            description="Root directory for sensor configuration and depth models",
        ),
        DeclareLaunchArgument(
            "capture_mode",
            default_value="real",
            description="Frame source: real DIGIT camera or synthetic mock",
        ),
        DeclareLaunchArgument(
            "serials",
            default_value="",
            description="Comma-separated sensor serials; empty auto-discovers configs",
        ),
        DeclareLaunchArgument(
            "model_device", default_value="cuda", description="cuda or cpu"
        ),
        DeclareLaunchArgument(
            "models_root",
            default_value=default_models,
            description=(
                "Force-model checkpoints; defaults to digit_sdk/models and may "
                "be overridden"
            ),
        ),
        DeclareLaunchArgument(
            "rate", default_value="30.0", description="Inference/publish rate in Hz"
        ),
        DeclareLaunchArgument(
            "publish_raw",
            default_value="true",
            description="Publish per-sensor BGR camera images",
        ),
        DeclareLaunchArgument(
            "publish_depth",
            default_value="true",
            description="Publish per-sensor 32FC1 depth images in metres",
        ),
        DeclareLaunchArgument(
            "publish_pointcloud",
            default_value="false",
            description="Derive and publish per-sensor point clouds",
        ),
        DeclareLaunchArgument(
            "publish_force",
            default_value="false",
            description=(
                "Run force only for sensors with force.enable_force: true"
            ),
        ),
        DeclareLaunchArgument(
            "color_pointcloud_with_force",
            default_value="false",
            description="Add latest force RGB as the point-cloud rgb field",
        ),
        DeclareLaunchArgument(
            "force_rate",
            default_value="30.0",
            description="Force estimation rate in Hz",
        ),
        DeclareLaunchArgument(
            "depth_cutoff",
            default_value="0.1",
            description="Post-process depth cutoff in millimetres; 0 disables it",
        ),
        DeclareLaunchArgument(
            "point_sample_mm",
            default_value="0.2",
            description="Point-cloud sample spacing in mm; 0 requests every pixel",
        ),
        DeclareLaunchArgument(
            "calibration_topics",
            default_value="{}",
            description="JSON map from tactile serial to calibration topic",
        ),
        DeclareLaunchArgument(
            "shm_connect_timeout",
            default_value="30.0",
            description="Seconds to wait for surface SHM to appear at startup",
        ),
        DeclareLaunchArgument(
            "capture_fps",
            default_value="30.0",
            description="Camera capture FPS override; empty keeps per-sensor YAML",
        ),
        DeclareLaunchArgument(
            "config_path",
            default_value="",
            description="Selected system config for tactile affinity",
        ),
        OpaqueFunction(function=launch_setup),
    ])
