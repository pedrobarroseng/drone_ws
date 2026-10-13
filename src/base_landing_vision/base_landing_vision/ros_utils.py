"""Funções auxiliares compartilhadas pelos nós ROS 2."""
from typing import Dict, List, Optional

import numpy as np
from rclpy.time import Time

from base_landing_vision.core.depth import depth_to_meters


def parse_id_list(text: str) -> Optional[List[int]]:
    """'1, 2, 5' -> [1, 2, 5];  '' -> None (aceita todos)."""
    text = (text or "").strip()
    if not text:
        return None
    return [int(x) for x in text.replace(";", ",").split(",") if x.strip()]


def parse_id_lengths(text: str) -> Dict[int, float]:
    """'10:0.30, 20:0.05' -> {10: 0.30, 20: 0.05}  (tamanho do lado em METROS)."""
    out: Dict[int, float] = {}
    for item in (text or "").replace(";", ",").split(","):
        if ":" in item:
            k, v = item.split(":")
            out[int(k.strip())] = float(v.strip())
    return out


def camera_info_to_kd(msg):
    """CameraInfo -> (K 3x3, D) ou (None, None) se não houver calibração."""
    K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
    if K[0, 0] <= 0 or K[1, 1] <= 0:
        return None, None
    D = np.array(msg.d, dtype=np.float64).ravel()
    if D.size == 0:
        D = np.zeros(5)
    return K, D


def stamp_age_ms(node, stamp) -> float:
    """Idade da mensagem: agora - header.stamp (ms). Base para medir latência."""
    return (node.get_clock().now() - Time.from_msg(stamp)).nanoseconds / 1e6


class DepthCache:
    """Guarda o último mapa de profundidade e diz se ele é "fresco" o bastante
    para ser combinado com uma imagem colorida de um certo instante.

    (Uma alternativa mais rigorosa é message_filters.ApproximateTimeSynchronizer.
     Aqui usamos um cache simples porque a profundidade é opcional.)
    """

    def __init__(self, bridge, max_age_s: float = 0.15):
        self.bridge = bridge
        self.max_age_s = max_age_s
        self.depth_m = None
        self.stamp = None

    def update(self, msg):
        raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        self.depth_m = depth_to_meters(raw, msg.encoding)
        self.stamp = Time.from_msg(msg.header.stamp)

    def get_for(self, stamp_msg):
        if self.depth_m is None:
            return None
        dt = abs((Time.from_msg(stamp_msg) - self.stamp).nanoseconds) / 1e9
        return self.depth_m if dt <= self.max_age_s else None
