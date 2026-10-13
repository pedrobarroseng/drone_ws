"""
Detector de bases por marcador ArUco — lógica pura, sem ROS.

Fluxo:  imagem BGR -> cinza -> detectar cantos/IDs -> solvePnP por marcador
        -> lista de MarkerDetection (id, cantos, pose, centro em pixels)

Suporta TAMANHOS DIFERENTES por ID. Isso permite uma base com um marcador
grande (visível de longe) e um pequeno no centro (visível de perto, quando
o grande já saiu do campo de visão) — técnica comum em pouso de drones.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional

import cv2
import numpy as np

from .aruco_compat import MarkerDetectorCompat, draw_detected
from .pose import PoseResult, estimate_marker_pose


@dataclass
class MarkerDetection:
    marker_id: int
    corners: np.ndarray        # (4, 2) pixels
    center_px: np.ndarray      # (2,) pixels
    marker_length: float       # metros
    pose: Optional[PoseResult]  # None se não houver calibração


class ArucoBaseDetector:
    def __init__(self, dictionary_name: str = "DICT_4X4_50",
                 default_marker_length: float = 0.15,
                 marker_lengths: Optional[Dict[int, float]] = None,
                 allowed_ids: Optional[List[int]] = None,
                 corner_refinement: str = "subpix",
                 max_reproj_error_px: float = 3.0):
        self.detector = MarkerDetectorCompat(dictionary_name, corner_refinement)
        # Pose com erro de reprojeção alto = cantos ruins (desfoque, oclusão) ou
        # calibração errada. Melhor não publicar do que publicar lixo.
        self.max_reproj_error_px = max_reproj_error_px
        self.default_marker_length = default_marker_length
        self.marker_lengths = marker_lengths or {}
        self.allowed_ids = set(allowed_ids) if allowed_ids else None
        self.K: Optional[np.ndarray] = None
        self.dist: Optional[np.ndarray] = None

    def set_calibration(self, K: np.ndarray, dist: np.ndarray) -> None:
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.dist = np.asarray(dist, dtype=np.float64).ravel()

    @property
    def calibrated(self) -> bool:
        return self.K is not None

    def length_for(self, marker_id: int) -> float:
        return self.marker_lengths.get(marker_id, self.default_marker_length)

    def process(self, image: np.ndarray) -> List[MarkerDetection]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        corners, ids = self.detector.detect(gray)
        results: List[MarkerDetection] = []
        if ids is None:
            return results

        for c, i in zip(corners, ids.ravel()):
            mid = int(i)
            if self.allowed_ids is not None and mid not in self.allowed_ids:
                continue
            pts = np.asarray(c, dtype=np.float64).reshape(4, 2)
            length = self.length_for(mid)
            pose = None
            if self.calibrated:
                try:
                    pose = estimate_marker_pose(pts, length, self.K, self.dist)
                    if pose.reproj_error_px > self.max_reproj_error_px:
                        pose = None
                except (RuntimeError, cv2.error):
                    pose = None
            results.append(MarkerDetection(mid, pts, pts.mean(axis=0), length, pose))
        return results

    def draw(self, image: np.ndarray, detections: List[MarkerDetection]) -> np.ndarray:
        """Desenha cantos, IDs e eixos 3D (x vermelho, y verde, z azul)."""
        out = image.copy()
        if not detections:
            return out
        corners = [d.corners.reshape(1, 4, 2).astype(np.float32) for d in detections]
        ids = np.array([[d.marker_id] for d in detections], dtype=np.int32)
        draw_detected(out, corners, ids)
        for d in detections:
            if d.pose is None:
                continue
            cv2.drawFrameAxes(out, self.K, self.dist, d.pose.rvec, d.pose.tvec,
                              d.marker_length * 0.5, 2)
            t = d.pose.tvec.ravel()
            txt = f"id{d.marker_id} z={t[2]:.2f}m d={d.pose.distance:.2f}m"
            org = (int(d.corners[:, 0].min()), int(d.corners[:, 1].min()) - 10)
            put_label(out, txt, org)
        return out


def put_label(img, text, org, color=(0, 255, 255), scale=0.5):
    """Texto com fundo preto (legível sobre qualquer imagem)."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = max(0, org[0]), max(h + 2, org[1])
    cv2.rectangle(img, (x - 2, y - h - 3), (x + w + 2, y + base), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
