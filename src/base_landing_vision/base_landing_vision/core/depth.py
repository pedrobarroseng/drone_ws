"""
Utilitários para usar o mapa de profundidade de uma câmera estéreo (ZED).

O QUE A ZED ENTREGA
  O tópico depth/depth_registered é uma imagem 32FC1 (float, em METROS) alinhada
  ("registrada") com a imagem RGB/esquerda retificada. Ou seja: o pixel (u, v)
  da imagem colorida corresponde ao pixel (u, v) do mapa de profundidade.
  Pixels sem medida válida vêm como NaN, +inf ou -inf.
  (Se o parâmetro openni_depth_mode da ZED estiver ligado, vem 16UC1 em mm.)

DEPROJEÇÃO (pixel + profundidade -> ponto 3D)
  Invertendo o modelo pinhole:
      X = (u - cx) * Z / fx
      Y = (v - cy) * Z / fy
      Z = profundidade lida no mapa
"""
import cv2
import numpy as np


def depth_to_meters(depth: np.ndarray, encoding: str) -> np.ndarray:
    """Converte a imagem de profundidade para float32 em metros."""
    if encoding in ("16UC1", "mono16"):
        d = depth.astype(np.float32) / 1000.0
        d[depth == 0] = np.nan
        return d
    return depth.astype(np.float32, copy=False)


def robust_depth_in_polygon(depth_m: np.ndarray, polygon_px: np.ndarray,
                            shrink: float = 0.6, min_valid: int = 5):
    """Mediana da profundidade dentro de um polígono (ex.: os 4 cantos do marcador).

    shrink < 1 encolhe o polígono em direção ao centro, para evitar pegar
    pixels da borda (onde a profundidade "vaza" para o fundo).
    Retorna (profundidade_mediana, n_pixels_validos) ou (None, n).
    Por que mediana e não média? A mediana ignora outliers (buracos, reflexos).
    """
    poly = np.asarray(polygon_px, dtype=np.float64).reshape(-1, 2)
    center = poly.mean(axis=0)
    poly = center + shrink * (poly - center)

    mask = np.zeros(depth_m.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(poly).astype(np.int32), 255)
    vals = depth_m[mask > 0]
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if vals.size < min_valid:
        return None, int(vals.size)
    return float(np.median(vals)), int(vals.size)


def robust_depth_at(depth_m: np.ndarray, u: float, v: float, half_window: int = 3,
                    min_valid: int = 3):
    """Mediana da profundidade numa janela quadrada em torno de (u, v)."""
    h, w = depth_m.shape[:2]
    u0, v0 = int(round(u)), int(round(v))
    x0, x1 = max(0, u0 - half_window), min(w, u0 + half_window + 1)
    y0, y1 = max(0, v0 - half_window), min(h, v0 + half_window + 1)
    vals = depth_m[y0:y1, x0:x1].ravel()
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if vals.size < min_valid:
        return None
    return float(np.median(vals))


def deproject(u: float, v: float, z: float, K: np.ndarray, dist: np.ndarray = None):
    """Pixel (u, v) + profundidade Z -> ponto 3D (X, Y, Z) no referencial óptico.

    Se 'dist' for fornecido, o pixel é primeiro corrigido da distorção.
    (Para a ZED a imagem já é retificada, então dist ~ 0.)
    """
    if dist is not None and np.any(np.abs(dist) > 1e-12):
        pt = np.array([[[u, v]]], dtype=np.float64)
        xn, yn = cv2.undistortPoints(pt, K, dist).ravel()  # coordenadas normalizadas
        return np.array([xn * z, yn * z, z])
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z])
