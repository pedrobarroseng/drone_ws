from glob import glob
import os

from setuptools import find_packages, setup

package_name = "base_landing_vision"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Pedro de Barros Vieira",
    maintainer_email="misterpedro321@gmail.com",
    description="Detecção de bases de pouso (ArUco e cor/forma) com webcam e ZED em ROS 2.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "webcam_node = base_landing_vision.webcam_node:main",
            "aruco_node = base_landing_vision.aruco_node:main",
            "color_base_node = base_landing_vision.color_base_node:main",
            "depth_eval_node = base_landing_vision.depth_eval_node:main",
            "gen_marker = base_landing_vision.tools.gen_marker:main",
            "calibrate_camera = base_landing_vision.tools.calibrate_camera:main",
            "hsv_tuner = base_landing_vision.tools.hsv_tuner:main",
        ],
    },
)
