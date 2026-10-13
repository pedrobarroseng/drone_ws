"""
ZED + detecção de base (ArUco por PnP E profundidade estéreo, para comparar).

    ros2 launch base_landing_vision zed.launch.py camera_model:=zed2i
    ros2 launch base_landing_vision zed.launch.py method:=both eval:=true
    # ZED já rodando em outro terminal / no drone:
    ros2 launch base_landing_vision zed.launch.py start_zed:=false

topic_style:
    new -> zed_ros2_wrapper >= 5.1  (~/rgb/color/rect/image, ~/rgb/color/rect/camera_info)
    old -> versões anteriores       (~/rgb/image_rect_color,  ~/rgb/camera_info)
  Na dúvida:  ros2 topic list | grep zed
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PKG = "base_landing_vision"


def setup(context, *_args, **_kw):
    share = get_package_share_directory(PKG)
    a = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    cam = a("camera_name")
    base = f"/{cam}/zed_node"
    if a("topic_style") == "old":
        image, info = f"{base}/rgb/image_rect_color", f"{base}/rgb/camera_info"
    else:
        image, info = f"{base}/rgb/color/rect/image", f"{base}/rgb/color/rect/camera_info"
    depth = f"{base}/depth/depth_registered"
    use_depth = a("use_depth").lower() == "true"
    method = a("method")

    actions = []
    if a("start_zed").lower() == "true":
        zed_launch = os.path.join(get_package_share_directory("zed_wrapper"),
                                  "launch", "zed_camera.launch.py")
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(zed_launch),
            launch_arguments={"camera_model": a("camera_model"), "camera_name": cam}.items(),
        ))

    remaps = [("image", image), ("camera_info", info), ("depth", depth)]
    if method in ("aruco", "both"):
        actions.append(Node(
            package=PKG, executable="aruco_node", name="aruco_detector", output="screen",
            parameters=[os.path.join(share, "config", "aruco.yaml"), {
                "marker_length": float(a("marker_length")), "dictionary": a("dictionary"),
                "use_depth": use_depth}],
            remappings=remaps,
        ))
    if method in ("color", "both"):
        actions.append(Node(
            package=PKG, executable="color_base_node", name="color_base_detector", output="screen",
            parameters=[os.path.join(share, "config", "color_base.yaml"), {"use_depth": use_depth}],
            remappings=remaps,
        ))
    if a("eval").lower() == "true":
        actions.append(Node(
            package=PKG, executable="depth_eval_node", name="depth_eval", output="screen",
            parameters=[{"label": "zed", "method": "aruco"}],
            remappings=[("target_pose", "/aruco_detector/target_pose"),
                        ("target_depth_stereo", "/aruco_detector/target_depth_stereo"),
                        ("latency_ms", "/aruco_detector/latency_ms")],
        ))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("start_zed", default_value="true"),
        DeclareLaunchArgument("camera_model", default_value="zed2i",
                              description="zed | zedm | zed2 | zed2i | zedx | zedxm ..."),
        DeclareLaunchArgument("camera_name", default_value="zed"),
        DeclareLaunchArgument("topic_style", default_value="new", description="new | old"),
        DeclareLaunchArgument("method", default_value="aruco", description="aruco | color | both"),
        DeclareLaunchArgument("use_depth", default_value="true"),
        DeclareLaunchArgument("marker_length", default_value="0.15"),
        DeclareLaunchArgument("dictionary", default_value="DICT_4X4_50"),
        DeclareLaunchArgument("eval", default_value="false"),
        OpaqueFunction(function=setup),
    ])
