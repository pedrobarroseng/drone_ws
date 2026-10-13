"""
Nó ROS 2: detecção de base por COR (HSV) + FORMA.  Método sem marcador fiducial.

Os limiares são PARÂMETROS DINÂMICOS com faixas declaradas, então aparecem como
CONTROLES DESLIZANTES no rqt_reconfigure:
        ros2 run rqt_reconfigure rqt_reconfigure
Ajuste olhando o tópico ~/mask no rqt_image_view, e depois salve os valores:
        ros2 param dump /color_base_detector > minha_calibracao_cor.yaml

ENTRADAS:  image, camera_info, depth (opcional)
SAÍDAS (~ = /color_base_detector):
    ~/target_pixel  geometry_msgs/PointStamped  (x=u, y=v em pixels; z=área)
    ~/target_point  geometry_msgs/PointStamped  posição 3D (m) no ref. óptico:
                       - com profundidade (ZED): mediana do depth no contorno
                       - sem profundidade: por tamanho aparente, se real_diameter_m > 0
    ~/mask          sensor_msgs/Image (mono8)
    ~/debug_image   sensor_msgs/Image
    ~/processing_ms, ~/latency_ms  std_msgs/Float64
"""
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, PointStamped
from rcl_interfaces.msg import (FloatingPointRange, IntegerRange, ParameterDescriptor,
                                SetParametersResult)
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float64

from base_landing_vision.core.color_detection import (ColorBaseDetector, HSVConfig,
                                                      monocular_range_from_size)
from base_landing_vision.core.depth import deproject, robust_depth_in_polygon
from base_landing_vision.ros_utils import DepthCache, camera_info_to_kd, stamp_age_ms

# nome -> (padrão, mínimo, máximo, passo)  — inteiros
INT_PARAMS = {
    "h_min": (0, 0, 179, 1), "h_max": (179, 0, 179, 1),
    "s_min": (100, 0, 255, 1), "s_max": (255, 0, 255, 1),
    "v_min": (80, 0, 255, 1), "v_max": (255, 0, 255, 1),
    "blur_ksize": (5, 0, 31, 1), "open_ksize": (5, 0, 31, 1), "close_ksize": (9, 0, 51, 1),
    "min_area_px": (400, 0, 100000, 1), "vertices": (0, 0, 12, 1),
}
# passo 0.0 = contínuo (evita erros de arredondamento na validação do ROS)
FLOAT_PARAMS = {
    "min_circularity": (0.0, 0.0, 1.0, 0.0), "max_circularity": (1.2, 0.0, 1.5, 0.0),
    "min_solidity": (0.0, 0.0, 1.0, 0.0), "approx_eps": (0.03, 0.005, 0.2, 0.0),
}


class ColorBaseNode(Node):
    def __init__(self):
        super().__init__("color_base_detector")
        for name, (dflt, lo, hi, step) in INT_PARAMS.items():
            self.declare_parameter(name, dflt, ParameterDescriptor(
                integer_range=[IntegerRange(from_value=lo, to_value=hi, step=step)]))
        for name, (dflt, lo, hi, step) in FLOAT_PARAMS.items():
            self.declare_parameter(name, dflt, ParameterDescriptor(
                floating_point_range=[FloatingPointRange(from_value=lo, to_value=hi, step=step)]))
        self.declare_parameter("use_depth", False)
        self.declare_parameter("real_diameter_m", 0.0)   # diâmetro real da base (0 = desconhecido)
        self.declare_parameter("depth_max_age_s", 0.15)

        self.cfg = HSVConfig(**{n: self.get_parameter(n).value
                                for n in list(INT_PARAMS) + list(FLOAT_PARAMS)})
        self.detector = ColorBaseDetector(self.cfg)
        self.add_on_set_parameters_callback(self._on_params)

        self.use_depth = bool(self.get_parameter("use_depth").value)
        self.real_diameter = float(self.get_parameter("real_diameter_m").value)
        self.bridge = CvBridge()
        self.depth = DepthCache(self.bridge, float(self.get_parameter("depth_max_age_s").value))
        self.K = None
        self.D = None

        self.create_subscription(Image, "image", self._on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "camera_info", self._on_info, qos_profile_sensor_data)
        if self.use_depth:
            self.create_subscription(Image, "depth", self.depth.update, qos_profile_sensor_data)

        self.pub_px = self.create_publisher(PointStamped, "~/target_pixel", 10)
        self.pub_pt = self.create_publisher(PointStamped, "~/target_point", 10)
        self.pub_mask = self.create_publisher(Image, "~/mask", 2)
        self.pub_dbg = self.create_publisher(Image, "~/debug_image", 2)
        self.pub_proc = self.create_publisher(Float64, "~/processing_ms", 10)
        self.pub_lat = self.create_publisher(Float64, "~/latency_ms", 10)

    def _on_params(self, params):
        """Chamado quando alguém muda um parâmetro (rqt_reconfigure, ros2 param set)."""
        for prm in params:
            if hasattr(self.cfg, prm.name):
                setattr(self.cfg, prm.name, prm.value)
            elif prm.name == "real_diameter_m":
                self.real_diameter = float(prm.value)
        return SetParametersResult(successful=True)

    def _on_info(self, msg):
        K, D = camera_info_to_kd(msg)
        if K is not None:
            self.K, self.D = K, D

    def _on_image(self, msg):
        t0 = time.perf_counter()
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        cands, mask = self.detector.process(frame)

        if cands:
            best = cands[0]
            u, v = best.centroid
            px = PointStamped()
            px.header = msg.header
            px.point = Point(x=float(u), y=float(v), z=float(best.area))
            self.pub_px.publish(px)
            p3 = self._estimate_3d(msg, best)
            if p3 is not None:
                pt = PointStamped()
                pt.header = msg.header
                pt.point = Point(x=float(p3[0]), y=float(p3[1]), z=float(p3[2]))
                self.pub_pt.publish(pt)

        self.pub_proc.publish(Float64(data=(time.perf_counter() - t0) * 1000.0))
        self.pub_lat.publish(Float64(data=stamp_age_ms(self, msg.header.stamp)))

        if self.pub_mask.get_subscription_count() > 0:
            m = self.bridge.cv2_to_imgmsg(mask, encoding="mono8")
            m.header = msg.header
            self.pub_mask.publish(m)
        if self.pub_dbg.get_subscription_count() > 0:
            d = self.bridge.cv2_to_imgmsg(ColorBaseDetector.draw(frame, cands), encoding="bgr8")
            d.header = msg.header
            self.pub_dbg.publish(d)

    def _estimate_3d(self, msg, cand):
        if self.K is None:
            return None
        u, v = cand.centroid
        if self.use_depth:
            depth = self.depth.get_for(msg.header.stamp)
            if depth is not None:
                sx, sy = depth.shape[1] / msg.width, depth.shape[0] / msg.height
                contour = cand.contour.reshape(-1, 2).astype(np.float64) * np.array([sx, sy])
                hull = cv2.convexHull(contour.astype(np.float32)).reshape(-1, 2)
                z, _n = robust_depth_in_polygon(depth, hull, shrink=0.5)
                if z is not None:
                    return deproject(u, v, z, self.K)
        if self.real_diameter > 0:
            z = monocular_range_from_size(cand.equiv_diameter_px, self.real_diameter, self.K[0, 0])
            if z is not None:
                return deproject(u, v, z, self.K, self.D)
        return None


def main(args=None):
    rclpy.init(args=args)
    node = ColorBaseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
