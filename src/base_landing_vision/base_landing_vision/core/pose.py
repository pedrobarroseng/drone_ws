"""
Estimativa de pose de um marcador quadrado (problema Perspective-n-Point).

IDEIA CENTRAL
  Sabemos onde os 4 cantos do marcador estão no MUNDO (num referencial preso
  ao marcador, em metros) e onde eles aparecem na IMAGEM (em pixels).
  Conhecendo a matriz intrínseca K da câmera, o solvePnP encontra a rotação R
  e a translação t tais que:

        s * [u, v, 1]^T = K * (R * P_marcador + t)

  t = posição do centro do marcador no referencial ÓPTICO da câmera:
        x -> para a direita na imagem
        y -> para baixo na imagem
        z -> para frente (saindo da lente)
  Então t[2] é a "profundidade" (distância ao longo do eixo óptico).
  ||t|| é a distância euclidiana até o centro do marcador.

REFERENCIAL DO MARCADOR (convenção OpenCV):
  origem no centro, x para a direita, y para cima, z saindo do papel
  (apontando para a câmera quando ela vê o marcador de frente).

POR QUE VÁRIOS SOLVERS?
  Para 4 pontos coplanares existem, em geral, DUAS poses que explicam quase
  igualmente bem a imagem ("ambiguidade de flip"): com marcadores pequenos,
  distantes ou vistos quase de frente, as duas ficam parecidas e a orientação
  "pula" entre elas. O IPPE devolve as duas; guardamos a razão entre os erros
  para você poder estudar isso (ambiguity_ratio perto de 1 = ambíguo).

  Na prática, testes com imagens sintéticas mostraram que o IPPE/IPPE_SQUARE
  do OpenCV 5 devolve uma pose ESPELHADA quando o marcador está exatamente de
  frente para a câmera — justamente o caso do drone descendo sobre a base.
  Por isso geramos candidatos com vários métodos (IPPE, SQPnP, iterativo),
  refinamos cada um com Levenberg-Marquardt e ficamos com o de MENOR erro de
  reprojeção, calculado por nós mesmos. Robusto a diferenças entre versões.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np


def marker_object_points(marker_length: float) -> np.ndarray:
    """Cantos do marcador no referencial do marcador (ordem exigida pelo IPPE_SQUARE)."""
    h = marker_length / 2.0
    return np.array(
        [
            [-h, h, 0.0],   # 0 superior-esquerdo
            [h, h, 0.0],    # 1 superior-direito
            [h, -h, 0.0],   # 2 inferior-direito
            [-h, -h, 0.0],  # 3 inferior-esquerdo
        ],
        dtype=np.float64,
    )


@dataclass
class PoseResult:
    rvec: np.ndarray            # vetor de rotação (Rodrigues), 3x1
    tvec: np.ndarray            # translação em metros, 3x1
    reproj_error_px: float      # erro RMS de reprojeção da melhor solução
    ambiguity_ratio: float      # erro(2ª solução) / erro(1ª). Perto de 1 => ambíguo

    @property
    def distance(self) -> float:
        return float(np.linalg.norm(self.tvec))

    @property
    def depth(self) -> float:
        return float(self.tvec[2])


def reprojection_rms(obj_pts, img_pts, rvec, tvec, K, dist) -> float:
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
    return float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_pts) ** 2, axis=1))))


def _rotation_angle_deg(rvec_a, rvec_b) -> float:
    Ra, _ = cv2.Rodrigues(rvec_a)
    Rb, _ = cv2.Rodrigues(rvec_b)
    c = np.clip((np.trace(Ra.T @ Rb) - 1.0) / 2.0, -1.0, 1.0)
    return math.degrees(math.acos(c))


_SOLVERS = [cv2.SOLVEPNP_IPPE, cv2.SOLVEPNP_ITERATIVE]
if hasattr(cv2, "SOLVEPNP_SQPNP"):  # OpenCV >= 4.5.3
    _SOLVERS.insert(1, cv2.SOLVEPNP_SQPNP)


def estimate_marker_pose(corners_px: np.ndarray, marker_length: float,
                         K: np.ndarray, dist: np.ndarray) -> PoseResult:
    """corners_px: (4,2) ou (1,4,2) em pixels, na ordem do ArUco."""
    img_pts = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    obj_pts = marker_object_points(marker_length)

    # 1) candidatos de vários solvers
    candidates = []
    for flag in _SOLVERS:
        try:
            # reprojectionError pré-alocado em float: contorna um bug do binding
            # Python no OpenCV 4.2 (Ubuntu 20.04 / ROS Foxy), que senão dá erro de tipo.
            n, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                obj_pts, img_pts, K, dist, flags=flag,
                reprojectionError=np.zeros((2, 1), dtype=np.float64))
        except cv2.error:
            continue
        for r, t in zip(rvecs[:n], tvecs[:n]):
            r = np.asarray(r, np.float64).reshape(3, 1)
            t = np.asarray(t, np.float64).reshape(3, 1)
            if t[2, 0] <= 0:          # marcador atrás da câmera: fisicamente impossível
                continue
            # 2) refino não linear (minimiza o erro de reprojeção)
            try:
                r, t = cv2.solvePnPRefineLM(obj_pts, img_pts, K, dist, r, t)
            except cv2.error:
                pass
            candidates.append((reprojection_rms(obj_pts, img_pts, r, t, K, dist), r, t))
    if not candidates:
        raise RuntimeError("solvePnP não encontrou solução")

    # 3) melhor = menor erro; ambiguidade = melhor solução DISTINTA (>5° de diferença)
    candidates.sort(key=lambda c: c[0])
    best_err, best_r, best_t = candidates[0]
    ratio = float("inf")
    for err, r, _t in candidates[1:]:
        if _rotation_angle_deg(best_r, r) > 5.0:
            ratio = err / max(best_err, 1e-6)
            break

    return PoseResult(rvec=best_r, tvec=best_t, reproj_error_px=best_err, ambiguity_ratio=ratio)


def rotation_matrix_to_quaternion(R: np.ndarray):
    """Converte matriz de rotação 3x3 em quatérnio (x, y, z, w) — formato do ROS.

    Implementado aqui para não depender do pacote tf_transformations.
    """
    R = np.asarray(R, dtype=np.float64)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def rvec_to_quaternion(rvec: np.ndarray):
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
    return rotation_matrix_to_quaternion(R)


def rvec_to_euler_deg(rvec: np.ndarray):
    """Ângulos roll, pitch, yaw (graus, convenção ZYX) — apenas para leitura humana."""
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
    sy = math.hypot(R[0, 0], R[1, 0])
    if sy > 1e-6:
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = 0.0
    return tuple(math.degrees(a) for a in (roll, pitch, yaw))
