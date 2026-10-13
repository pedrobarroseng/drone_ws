"""
Leitura/escrita de arquivos de calibração no formato do ROS
(o mesmo gerado por `ros2 run camera_calibration cameracalibrator`, arquivo ost.yaml).

Exemplo de arquivo:
    image_width: 640
    image_height: 480
    camera_name: webcam
    camera_matrix: {rows: 3, cols: 3, data: [fx, 0, cx, 0, fy, cy, 0, 0, 1]}
    distortion_model: plumb_bob
    distortion_coefficients: {rows: 1, cols: 5, data: [k1, k2, p1, p2, k3]}
    rectification_matrix: {rows: 3, cols: 3, data: [1,0,0, 0,1,0, 0,0,1]}
    projection_matrix: {rows: 3, cols: 4, data: [fx,0,cx,0, 0,fy,cy,0, 0,0,1,0]}
"""
from dataclasses import dataclass
from typing import List

import numpy as np
import yaml


@dataclass
class CameraCalibration:
    width: int
    height: int
    K: np.ndarray        # 3x3
    D: np.ndarray        # (N,)
    R: np.ndarray        # 3x3
    P: np.ndarray        # 3x4
    distortion_model: str = "plumb_bob"
    camera_name: str = "camera"

    def scaled(self, width: int, height: int) -> "CameraCalibration":
        """Ajusta K e P se a imagem estiver em outra resolução (mesma proporção!)."""
        sx, sy = width / self.width, height / self.height
        K = self.K.copy(); P = self.P.copy()
        K[0, :] *= sx; K[1, :] *= sy
        P[0, :] *= sx; P[1, :] *= sy
        return CameraCalibration(width, height, K, self.D.copy(), self.R.copy(), P,
                                 self.distortion_model, self.camera_name)


def load_calibration(path: str) -> CameraCalibration:
    with open(path, "r") as f:
        y = yaml.safe_load(f)
    K = np.array(y["camera_matrix"]["data"], dtype=np.float64).reshape(3, 3)
    D = np.array(y["distortion_coefficients"]["data"], dtype=np.float64).ravel()
    R = np.array(y.get("rectification_matrix", {}).get("data", np.eye(3).ravel()),
                 dtype=np.float64).reshape(3, 3)
    if "projection_matrix" in y:
        P = np.array(y["projection_matrix"]["data"], dtype=np.float64).reshape(3, 4)
    else:
        P = np.hstack([K, np.zeros((3, 1))])
    return CameraCalibration(int(y["image_width"]), int(y["image_height"]), K, D, R, P,
                             y.get("distortion_model", "plumb_bob"),
                             y.get("camera_name", "camera"))


def _mat(rows: int, cols: int, data) -> dict:
    return {"rows": rows, "cols": cols, "data": [float(x) for x in np.asarray(data).ravel()]}


def save_calibration(path: str, width: int, height: int, K: np.ndarray, D: np.ndarray,
                     camera_name: str = "webcam", extra_comments: List[str] = None) -> None:
    K = np.asarray(K, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64).ravel()
    P = np.hstack([K, np.zeros((3, 1))])
    data = {
        "image_width": int(width),
        "image_height": int(height),
        "camera_name": camera_name,
        "camera_matrix": _mat(3, 3, K),
        "distortion_model": "plumb_bob",
        "distortion_coefficients": _mat(1, len(D), D),
        "rectification_matrix": _mat(3, 3, np.eye(3)),
        "projection_matrix": _mat(3, 4, P),
    }
    with open(path, "w") as f:
        for line in extra_comments or []:
            f.write(f"# {line}\n")
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=None)
