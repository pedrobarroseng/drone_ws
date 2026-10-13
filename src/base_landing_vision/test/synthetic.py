"""
Gerador de cenas sintéticas com "verdade de campo" exata.

Renderiza um marcador ArUco numa pose conhecida (R, t) usando o modelo pinhole.
Serve para testar o pipeline SEM câmera — e é um ótimo exercício para entender
a projeção: os cantos 3D do marcador são projetados com cv2.projectPoints e a
imagem do marcador é "colada" com uma homografia (warpPerspective).
"""
import cv2
import numpy as np

from base_landing_vision.core.aruco_compat import generate_marker_image
from base_landing_vision.core.pose import marker_object_points

W, H = 1280, 720
K = np.array([[900.0, 0, 640.0], [0, 900.0, 360.0], [0, 0, 1]])
D = np.zeros(5)


def euler_to_rvec(roll_deg, pitch_deg, yaw_deg):
    r, p, y = np.radians([roll_deg, pitch_deg, yaw_deg])
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    rvec, _ = cv2.Rodrigues(Rz @ Ry @ Rx)
    return rvec


def facing_camera_rvec(tilt_deg=0.0, yaw_deg=0.0):
    """Marcador de frente para a câmera: z do marcador aponta para a câmera (-z óptico).
    Rotação de 180° em x leva z_marcador -> -z_câmera e y_marcador (cima) -> -y_câmera (cima na imagem).
    """
    R_face, _ = cv2.Rodrigues(np.array([np.pi, 0, 0]))
    R_extra, _ = cv2.Rodrigues(euler_to_rvec(tilt_deg, 0, yaw_deg))
    rvec, _ = cv2.Rodrigues(R_face @ R_extra)
    return rvec


def render_marker(marker_id, length_m, rvec, tvec, dictionary="DICT_4X4_50",
                  background=255, noise_std=0.0, seed=0):
    side = 400
    marker = generate_marker_image(dictionary, marker_id, side)
    img_pts, _ = cv2.projectPoints(marker_object_points(length_m), rvec,
                                   np.asarray(tvec, float), K, D)
    img_pts = img_pts.reshape(4, 2).astype(np.float32)
    src = np.array([[0, 0], [side, 0], [side, side], [0, side]], dtype=np.float32)
    Hm = cv2.getPerspectiveTransform(src, img_pts)
    # Marcador precisa de margem branca (zona quieta) ao redor -> fundo branco.
    canvas = np.full((H, W), background, np.uint8)
    warped = cv2.warpPerspective(marker, Hm, (W, H), flags=cv2.INTER_LINEAR,
                                 borderValue=0)
    m = cv2.warpPerspective(np.full_like(marker, 255), Hm, (W, H), borderValue=0)
    canvas[m > 127] = warped[m > 127]
    img = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    if noise_std > 0:
        rng = np.random.default_rng(seed)
        img = np.clip(img + rng.normal(0, noise_std, img.shape), 0, 255).astype(np.uint8)
    return img, img_pts


def depth_plane(rvec, tvec):
    """Mapa de profundidade (Z) exato de um plano infinito que contém o marcador."""
    R, _ = cv2.Rodrigues(rvec)
    n = R[:, 2]                     # normal do plano no ref. da câmera
    d = float(n @ np.asarray(tvec, float).ravel())
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
    denom = rays @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        z = d / denom
    z[(denom == 0) | (z <= 0)] = np.nan
    return z.astype(np.float32)
