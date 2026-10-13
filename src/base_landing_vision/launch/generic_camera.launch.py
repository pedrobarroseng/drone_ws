"""
Detector ArUco para QUALQUER câmera já publicando Image + CameraInfo (ex.: a OAK4-S).

    ros2 launch base_landing_vision generic_camera.launch.py \
        image:=/oak/rgb/image_raw camera_info:=/oak/rgb/camera_info label:=oak

Permite rodar exatamente o mesmo detector nas três câmeras (mesma tarefa,
mesmos parâmetros) — requisito do protocolo de comparação do relatório.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PKG = "base_landing_vision"


def setup(context, *_args, **_kw):
    share = get_package_share_directory(PKG)
    a = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    nodes = [Node(
        package=PKG, executable="aruco_node", name="aruco_detector", output="screen",
        parameters=[os.path.join(share, "config", "aruco.yaml"),
                    {"marker_length": float(a("marker_length")), "use_depth": bool(a("depth"))}],
        remappings=[("image", a("image")), ("camera_info", a("camera_info")),
                    ("depth", a("depth") or "depth_unused")],
    )]
    if a("eval").lower() == "true":
        nodes.append(Node(
            package=PKG, executable="depth_eval_node", name="depth_eval", output="screen",
            parameters=[{"label": a("label"), "method": "aruco"}],
            remappings=[("target_pose", "/aruco_detector/target_pose"),
                        ("target_depth_stereo", "/aruco_detector/target_depth_stereo"),
                        ("latency_ms", "/aruco_detector/latency_ms")],
        ))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("image", default_value="/oak/rgb/image_raw"),
        DeclareLaunchArgument("camera_info", default_value="/oak/rgb/camera_info"),
        DeclareLaunchArgument("depth", default_value="", description="tópico de profundidade (opcional)"),
        DeclareLaunchArgument("marker_length", default_value="0.15"),
        DeclareLaunchArgument("label", default_value="oak"),
        DeclareLaunchArgument("eval", default_value="false"),
        OpaqueFunction(function=setup),
    ])
