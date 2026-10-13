"""
Webcam + detecção de base.

    ros2 launch base_landing_vision webcam.launch.py
    ros2 launch base_landing_vision webcam.launch.py method:=color
    ros2 launch base_landing_vision webcam.launch.py calibration_file:=$HOME/webcam_calibration.yaml \
         marker_length:=0.148 eval:=true

Para ver:  ros2 run rqt_image_view rqt_image_view /aruco_detector/debug_image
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
    method = a("method")
    image, info = "/webcam/image_raw", "/webcam/camera_info"

    nodes = [Node(
        package=PKG, executable="webcam_node", name="webcam", namespace="webcam", output="screen",
        parameters=[{
            "device": a("device"), "width": int(a("width")), "height": int(a("height")),
            "fps": float(a("fps")), "calibration_file": a("calibration_file"),
            "frame_id": "webcam_optical_frame",
        }],
    )]

    if method in ("aruco", "both"):
        nodes.append(Node(
            package=PKG, executable="aruco_node", name="aruco_detector", output="screen",
            parameters=[os.path.join(share, "config", "aruco.yaml"), {
                "marker_length": float(a("marker_length")), "dictionary": a("dictionary"),
                "use_depth": False}],
            remappings=[("image", image), ("camera_info", info)],
        ))
    if method in ("color", "both"):
        nodes.append(Node(
            package=PKG, executable="color_base_node", name="color_base_detector", output="screen",
            parameters=[os.path.join(share, "config", "color_base.yaml"), {"use_depth": False}],
            remappings=[("image", image), ("camera_info", info)],
        ))
    if a("eval").lower() == "true":
        nodes.append(Node(
            package=PKG, executable="depth_eval_node", name="depth_eval", output="screen",
            parameters=[{"label": "webcam", "method": "aruco"}],
            remappings=[("target_pose", "/aruco_detector/target_pose"),
                        ("target_depth_stereo", "/aruco_detector/target_depth_stereo"),
                        ("latency_ms", "/aruco_detector/latency_ms")],
        ))
    return nodes


def generate_launch_description():
    share = get_package_share_directory(PKG)
    return LaunchDescription([
        DeclareLaunchArgument("device", default_value="0", description="índice ou /dev/videoN"),
        DeclareLaunchArgument("width", default_value="640"),
        DeclareLaunchArgument("height", default_value="480"),
        DeclareLaunchArgument("fps", default_value="30.0"),
        DeclareLaunchArgument("calibration_file",
                              default_value=os.path.join(share, "config", "webcam_calibration_EXEMPLO.yaml")),
        DeclareLaunchArgument("method", default_value="aruco", description="aruco | color | both"),
        DeclareLaunchArgument("marker_length", default_value="0.15"),
        DeclareLaunchArgument("dictionary", default_value="DICT_4X4_50"),
        DeclareLaunchArgument("eval", default_value="false", description="inicia o depth_eval"),
        OpaqueFunction(function=setup),
    ])
