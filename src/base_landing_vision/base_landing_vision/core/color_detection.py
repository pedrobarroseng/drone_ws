"""
Detecção de base por COR (HSV) + FORMA — segundo método, sem marcador fiducial.

PIPELINE
  1. BGR -> HSV
  2. Limiar em H, S, V  -> máscara binária
     (no OpenCV, H vai de 0 a 179. O vermelho fica nas DUAS pontas: ~0-10 e
      ~170-179. Por isso, se h_min > h_max tratamos como faixa que "dá a volta".)
  3. Abertura (remove pontinhos) e fechamento (fecha buracos) morfológicos
  4. Contornos externos -> filtros geométricos:
        área mínima (em pixels)
        circularidade = 4*pi*área / perímetro^2   (1 = círculo perfeito, ~0.785 = quadrado)
        número de vértices do polígono aproximado (approxPolyDP)
        solidez = área / área do fecho convexo (formas "cheias" ~1)
  5. Escolhe o melhor candidato (maior área por padrão)

LIMITAÇÃO (discutida no relatório):
  Uma mancha de cor não define orientação nem escala. Sem câmera estéreo, só
  dá para obter a DIREÇÃO do alvo (raio a partir da câmera). Com a ZED,
  combinamos o centroide com o mapa de profundidade para ter X, Y, Z.
  Uma alternativa monocular: se o DIÂMETRO REAL da base for conhecido,
  Z ≈ fx * diâmetro_real / diâmetro_em_pixels (estimativa por tamanho aparente).
"""
from dataclasses import dataclass, field
import math
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class HSVConfig:
    h_min: int = 0
    h_max: int = 179
    s_min: int = 100
    s_max: int = 255
    v_min: int = 80
    v_max: int = 255
    blur_ksize: int = 5          # suavização antes do HSV (ímpar; 0 desliga)
    open_ksize: int = 5          # abertura morfológica (0 desliga)
    close_ksize: int = 9         # fechamento morfológico (0 desliga)
    min_area_px: int = 400
    min_circularity: float = 0.0  # 0 desliga o filtro
    max_circularity: float = 1.2
    min_solidity: float = 0.0
    vertices: int = 0             # 0 = qualquer; 4 = quadrilátero; etc.
    approx_eps: float = 0.03      # tolerância do approxPolyDP (fração do perímetro)


@dataclass
class ColorCandidate:
    centroid: Tuple[float, float]
    area: float
    circularity: float
    solidity: float
    n_vertices: int
    equiv_diameter_px: float
    angle_deg: float              # ângulo do retângulo mínimo (orientação ambígua!)
    contour: np.ndarray = field(repr=False)


def _odd(k: int) -> int:
    return k if k % 2 == 1 else k + 1


def hsv_mask(bgr: np.ndarray, cfg: HSVConfig) -> np.ndarray:
    img = bgr
    if cfg.blur_ksize and cfg.blur_ksize > 1:
        k = _odd(cfg.blur_ksize)
        img = cv2.GaussianBlur(img, (k, k), 0)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    lo_sv = (cfg.s_min, cfg.v_min)
    hi_sv = (cfg.s_max, cfg.v_max)
    if cfg.h_min <= cfg.h_max:
        mask = cv2.inRange(hsv, (cfg.h_min, *lo_sv), (cfg.h_max, *hi_sv))
    else:  # faixa que "dá a volta" (vermelho)
        m1 = cv2.inRange(hsv, (cfg.h_min, *lo_sv), (179, *hi_sv))
        m2 = cv2.inRange(hsv, (0, *lo_sv), (cfg.h_max, *hi_sv))
        mask = cv2.bitwise_or(m1, m2)

    if cfg.open_ksize and cfg.open_ksize > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(cfg.open_ksize),) * 2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    if cfg.close_ksize and cfg.close_ksize > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(cfg.close_ksize),) * 2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


def find_candidates(mask: np.ndarray, cfg: HSVConfig) -> List[ColorCandidate]:
    found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = found[0] if len(found) == 2 else found[1]  # OpenCV 3 vs 4+
    out: List[ColorCandidate] = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < cfg.min_area_px:
            continue
        perim = cv2.arcLength(c, True)
        if perim <= 0:
            continue
        circ = 4.0 * math.pi * area / (perim * perim)
        if cfg.min_circularity > 0 and not (cfg.min_circularity <= circ <= cfg.max_circularity):
            continue
        hull_area = cv2.contourArea(cv2.convexHull(c))
        solidity = area / hull_area if hull_area > 0 else 0.0
        if solidity < cfg.min_solidity:
            continue
        approx = cv2.approxPolyDP(c, cfg.approx_eps * perim, True)
        if cfg.vertices and len(approx) != cfg.vertices:
            continue
        m = cv2.moments(c)
        if m["m00"] == 0:
            continue
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        (_, _), (_, _), ang = cv2.minAreaRect(c)
        out.append(ColorCandidate(
            centroid=(cx, cy), area=area, circularity=circ, solidity=solidity,
            n_vertices=len(approx), equiv_diameter_px=math.sqrt(4 * area / math.pi),
            angle_deg=ang, contour=c,
        ))
    out.sort(key=lambda k: k.area, reverse=True)
    return out


class ColorBaseDetector:
    def __init__(self, cfg: Optional[HSVConfig] = None):
        self.cfg = cfg or HSVConfig()

    def process(self, bgr: np.ndarray):
        mask = hsv_mask(bgr, self.cfg)
        return find_candidates(mask, self.cfg), mask

    @staticmethod
    def draw(bgr: np.ndarray, candidates: List[ColorCandidate], best_only: bool = False):
        out = bgr.copy()
        for i, c in enumerate(candidates[:1] if best_only else candidates):
            color = (0, 255, 0) if i == 0 else (0, 165, 255)
            cv2.drawContours(out, [c.contour], -1, color, 2)
            u, v = int(c.centroid[0]), int(c.centroid[1])
            cv2.drawMarker(out, (u, v), color, cv2.MARKER_CROSS, 20, 2)
            cv2.putText(out, f"A={int(c.area)} circ={c.circularity:.2f} n={c.n_vertices}",
                        (u + 10, v - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        return out


def monocular_range_from_size(equiv_diameter_px: float, real_diameter_m: float, fx: float):
    """Distância aproximada por tamanho aparente (modelo pinhole), visão de frente."""
    if equiv_diameter_px <= 0:
        return None
    return fx * real_diameter_m / equiv_diameter_px
