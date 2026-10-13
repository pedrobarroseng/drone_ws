"""
Nó ROS 2: publica a imagem de uma webcam USB + CameraInfo (calibração).

Tópicos publicados (relativos ao namespace, ex.: /webcam/...):
    image_raw    sensor_msgs/Image       (bgr8)
    camera_info  sensor_msgs/CameraInfo  (K, D, R, P do arquivo de calibração)

Por que publicar CameraInfo?
    Todo nó que quer medir algo em metros (pose do ArUco, deprojeção) precisa da
    matriz intrínseca K e da distorção D. No ROS a convenção é: cada imagem vem
    acompanhada de um CameraInfo com o MESMO header (stamp e frame_id).

Alternativa pronta: pacote v4l2_camera (`ros2 run v4l2_camera v4l2_camera_node`).
Este nó existe para você ver o que acontece "por dentro".

Exemplo:
    ros2 run base_landing_vision webcam_node --ros-args \
        -p device:=0 -p width:=640 -p height:=480 \
        -p calibration_file:=/caminho/webcam.yaml -r __ns:=/webcam
"""
import time

import cv2
import rclpy
from cv_bridge import CvBridge
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

from base_landing_vision.core.calibration_io import load_calibration


class WebcamNode(Node):
    def __init__(self):
        super().__init__("webcam")
        # dynamic_typing: aceita 0 (int) ou "/dev/video2" (str). O launch converte "0" em int!
        self.declare_parameter("device", "0", ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter("width", 640)
        self.declare_parameter("height", 480)
        self.declare_parameter("fps", 30.0)
        self.declare_parameter("frame_id", "webcam_optical_frame")
        self.declare_parameter("calibration_file", "")
        self.declare_parameter("fourcc", "MJPG")         # MJPG costuma permitir fps maior em USB

        dev = self.get_parameter("device").value
        w = int(self.get_parameter("width").value)
        h = int(self.get_parameter("height").value)
        fps = float(self.get_parameter("fps").value)
        self.frame_id = self.get_parameter("frame_id").value

        source = int(dev) if str(dev).isdigit() else dev
        self.cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(source)  # tenta backend padrão
        if not self.cap.isOpened():
            raise RuntimeError(f"Não consegui abrir a câmera '{dev}'. Veja `v4l2-ctl --list-devices`.")

        fourcc = self.get_parameter("fourcc").value
        if fourcc:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # menos quadros "velhos" na fila => menor latência

        real_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        real_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.get_logger().info(f"Câmera aberta: {real_w}x{real_h} @ {self.cap.get(cv2.CAP_PROP_FPS):.1f} fps")

        self.camera_info = self._build_camera_info(real_w, real_h)
        self.bridge = CvBridge()
        self.pub_img = self.create_publisher(Image, "image_raw", 10)
        self.pub_info = self.create_publisher(CameraInfo, "camera_info", 10)
        self.timer = self.create_timer(1.0 / max(fps, 1.0), self._tick)
        self._fail = 0

    def _build_camera_info(self, w, h):
        msg = CameraInfo()
        msg.width, msg.height = w, h
        path = self.get_parameter("calibration_file").value
        if not path:
            self.get_logger().warn(
                "Sem calibration_file: CameraInfo vazio => o detector achará os marcadores, "
                "mas NÃO calculará pose em metros. Calibre a câmera (veja o GUIA).")
            return msg
        calib = load_calibration(path)
        if (calib.width, calib.height) != (w, h):
            self.get_logger().warn(
                f"Calibração feita em {calib.width}x{calib.height}, imagem é {w}x{h}. "
                "Reescalando K (só é válido se a proporção for a mesma e sem recorte!).")
            calib = calib.scaled(w, h)
        msg.distortion_model = calib.distortion_model
        msg.k = calib.K.ravel().tolist()
        msg.d = calib.D.ravel().tolist()
        msg.r = calib.R.ravel().tolist()
        msg.p = calib.P.ravel().tolist()
        self.get_logger().info(f"Calibração carregada de {path}: fx={calib.K[0,0]:.1f} fy={calib.K[1,1]:.1f}")
        return msg

    def _tick(self):
        ok, frame = self.cap.read()
        stamp = self.get_clock().now().to_msg()  # carimbo logo após a captura
        if not ok:
            self._fail += 1
            if self._fail % 30 == 1:
                self.get_logger().warn("Falha ao ler quadro da câmera")
            time.sleep(0.01)
            return
        self._fail = 0
        img = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        img.header.stamp = stamp
        img.header.frame_id = self.frame_id
        self.camera_info.header = img.header
        self.pub_img.publish(img)
        self.pub_info.publish(self.camera_info)

    def destroy_node(self):
        self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = WebcamNode()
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
