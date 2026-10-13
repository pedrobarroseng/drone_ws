"""
Nó ROS 2: detecção de bases por marcador ArUco, com pose 6-DoF.

Funciona com QUALQUER câmera que publique Image + CameraInfo:
  webcam (webcam_node / v4l2_camera), ZED (zed_wrapper), OAK (depthai_ros_driver).

ENTRADAS (remapeie no launch):
    image        sensor_msgs/Image
    camera_info  sensor_msgs/CameraInfo
    depth        sensor_msgs/Image (opcional; ZED: depth/depth_registered)

SAÍDAS (no namespace privado do nó, ex.: /aruco_detector/...):
    poses               geometry_msgs/PoseArray    todos os marcadores vistos
    target_pose         geometry_msgs/PoseStamped  a base-alvo (por PnP)
    target_point_depth  geometry_msgs/PointStamped a base-alvo pela profundidade estéreo
    target_depth_pnp    std_msgs/Float64           z da base-alvo por PnP (m)
    target_depth_stereo std_msgs/Float64           z da base-alvo pela ZED (m)
    latency_ms          std_msgs/Float64           agora - stamp da imagem
    processing_ms       std_msgs/Float64           tempo só do processamento
    debug_image         sensor_msgs/Image          imagem anotada (só se alguém assinar)
    TF: <frame da câmera> -> aruco_<id>

Todas as poses estão no referencial ÓPTICO da câmera (x direita, y baixo, z frente).
"""
import time

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, PointStamped, Pose, PoseArray, PoseStamped, TransformStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float64
from tf2_ros import TransformBroadcaster

from base_landing_vision.core.aruco_detection import ArucoBaseDetector, put_label
from base_landing_vision.core.depth import deproject, robust_depth_in_polygon
from base_landing_vision.core.pose import rvec_to_quaternion
from base_landing_vision.ros_utils import (DepthCache, camera_info_to_kd, parse_id_lengths,
                                           parse_id_list, stamp_age_ms)


class ArucoNode(Node):
    def __init__(self):
        super().__init__("aruco_detector")
        p = self.declare_parameter
        p("dictionary", "DICT_4X4_50")
        p("marker_length", 0.15)          # lado do quadrado PRETO, em metros (meça com régua!)
        p("marker_lengths", "")           # tamanhos por ID: "10:0.30, 20:0.05"
        p("allowed_ids", "")              # "" = todos; "10,20" = só esses
        p("target_id", -1)                # -1 = o mais próximo
        p("corner_refinement", "subpix")
        p("publish_tf", True)
        p("use_depth", False)
        p("depth_max_age_s", 0.15)
        p("max_ambiguity_warn", 1.5)      # avisa se a pose estiver ambígua
        p("max_reproj_error_px", 3.0)     # descarta poses com erro de reprojeção maior

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.detector = ArucoBaseDetector(
            dictionary_name=g("dictionary"),
            default_marker_length=float(g("marker_length")),
            marker_lengths=parse_id_lengths(g("marker_lengths")),
            allowed_ids=parse_id_list(g("allowed_ids")),
            corner_refinement=g("corner_refinement"),
            max_reproj_error_px=float(g("max_reproj_error_px")),
        )
        self.target_id = int(g("target_id"))
        self.publish_tf = bool(g("publish_tf"))
        self.use_depth = bool(g("use_depth"))
        self.amb_warn = float(g("max_ambiguity_warn"))

        self.bridge = CvBridge()
        self.depth = DepthCache(self.bridge, float(g("depth_max_age_s")))

        # QoS "sensor data" (best effort) se conecta tanto a publicadores
        # reliable quanto best effort -> funciona com webcam, ZED e OAK.
        self.create_subscription(Image, "image", self._on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "camera_info", self._on_info, qos_profile_sensor_data)
        if self.use_depth:
            self.create_subscription(Image, "depth", self.depth.update, qos_profile_sensor_data)

        self.pub_poses = self.create_publisher(PoseArray, "~/poses", 10)
        self.pub_target = self.create_publisher(PoseStamped, "~/target_pose", 10)
        self.pub_point_depth = self.create_publisher(PointStamped, "~/target_point_depth", 10)
        self.pub_z_pnp = self.create_publisher(Float64, "~/target_depth_pnp", 10)
        self.pub_z_stereo = self.create_publisher(Float64, "~/target_depth_stereo", 10)
        self.pub_latency = self.create_publisher(Float64, "~/latency_ms", 10)
        self.pub_proc = self.create_publisher(Float64, "~/processing_ms", 10)
        self.pub_debug = self.create_publisher(Image, "~/debug_image", 2)
        self.tf_broadcaster = TransformBroadcaster(self)

        self._have_info = False
        self.get_logger().info(
            f"ArUco: dicionário={g('dictionary')} lado={g('marker_length')} m, "
            f"profundidade={'ON' if self.use_depth else 'OFF'}")

    # ------------------------------------------------------------------ callbacks
    def _on_info(self, msg: CameraInfo):
        K, D = camera_info_to_kd(msg)
        if K is None:
            return
        if not self._have_info:
            self.get_logger().info(f"CameraInfo recebido: fx={K[0,0]:.1f} fy={K[1,1]:.1f} "
                                   f"cx={K[0,2]:.1f} cy={K[1,2]:.1f}")
        self.detector.set_calibration(K, D)
        self._have_info = True

    def _on_image(self, msg: Image):
        t0 = time.perf_counter()
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        detections = self.detector.process(frame)

        if not self._have_info:
            self.get_logger().warn("Aguardando CameraInfo com calibração — sem pose em metros.",
                                   throttle_duration_sec=5.0)

        with_pose = [d for d in detections if d.pose is not None]
        self._publish_pose_array(msg.header, with_pose)
        target = self._select_target(with_pose)

        stereo_z = None
        if target is not None:
            self._publish_target(msg.header, target)
            if self.use_depth:
                stereo_z = self._publish_depth_fusion(msg, target)
            if target.pose.ambiguity_ratio < self.amb_warn:
                self.get_logger().warn(
                    f"Pose do id {target.marker_id} ambígua (razão {target.pose.ambiguity_ratio:.2f}). "
                    "Marcador pequeno/distante ou visto muito de frente.",
                    throttle_duration_sec=2.0)

        proc_ms = (time.perf_counter() - t0) * 1000.0
        self.pub_proc.publish(Float64(data=proc_ms))
        self.pub_latency.publish(Float64(data=stamp_age_ms(self, msg.header.stamp)))

        if self.pub_debug.get_subscription_count() > 0:
            dbg = self.detector.draw(frame, detections)
            if stereo_z is not None:
                put_label(dbg, f"estereo z={stereo_z:.3f} m", (10, 50), (255, 255, 0), 0.6)
            put_label(dbg, f"{len(detections)} marcador(es)  {proc_ms:.1f} ms", (10, 25), (0, 255, 0), 0.6)
            out = self.bridge.cv2_to_imgmsg(dbg, encoding="bgr8")
            out.header = msg.header
            self.pub_debug.publish(out)

    # ------------------------------------------------------------------ helpers
    def _select_target(self, dets):
        if not dets:
            return None
        if self.target_id >= 0:
            for d in dets:
                if d.marker_id == self.target_id:
                    return d
            return None
        return min(dets, key=lambda d: d.pose.distance)

    @staticmethod
    def _to_pose(det) -> Pose:
        t = det.pose.tvec.ravel()
        q = rvec_to_quaternion(det.pose.rvec)
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, t)
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, q)
        return pose

    def _publish_pose_array(self, header, dets):
        arr = PoseArray()
        arr.header = header
        arr.poses = [self._to_pose(d) for d in dets]
        self.pub_poses.publish(arr)
        if not self.publish_tf:
            return
        for d in dets:
            pose = arr.poses[dets.index(d)]
            tf = TransformStamped()
            tf.header = header
            tf.child_frame_id = f"aruco_{d.marker_id}"
            tf.transform.translation.x = pose.position.x
            tf.transform.translation.y = pose.position.y
            tf.transform.translation.z = pose.position.z
            tf.transform.rotation = pose.orientation
            self.tf_broadcaster.sendTransform(tf)

    def _publish_target(self, header, det):
        ps = PoseStamped()
        ps.header = header
        ps.pose = self._to_pose(det)
        self.pub_target.publish(ps)
        self.pub_z_pnp.publish(Float64(data=float(det.pose.tvec[2, 0])))

    def _publish_depth_fusion(self, msg, det):
        depth = self.depth.get_for(msg.header.stamp)
        if depth is None:
            self.get_logger().warn("Sem mapa de profundidade recente (verifique o tópico 'depth').",
                                   throttle_duration_sec=5.0)
            return None
        # Se a profundidade tiver outra resolução (ZED pode reduzir), reescala os cantos.
        sx = depth.shape[1] / msg.width
        sy = depth.shape[0] / msg.height
        corners = det.corners * np.array([sx, sy])
        z, n = robust_depth_in_polygon(depth, corners)
        if z is None:
            return None
        K = self.detector.K
        # Deprojeta o CENTRO do marcador na imagem colorida (K da imagem colorida).
        p = deproject(det.center_px[0], det.center_px[1], z, K)
        pt = PointStamped()
        pt.header = msg.header
        pt.point = Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
        self.pub_point_depth.publish(pt)
        self.pub_z_stereo.publish(Float64(data=z))
        return z


def main(args=None):
    rclpy.init(args=args)
    node = ArucoNode()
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
