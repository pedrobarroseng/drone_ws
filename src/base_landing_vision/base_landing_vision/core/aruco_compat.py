"""
Camada de compatibilidade da API ArUco do OpenCV.

POR QUE ISSO EXISTE?
  A API do módulo cv2.aruco mudou na versão 4.7 do OpenCV:
    - OpenCV <= 4.6 (ex.: Ubuntu 22.04/Humble = 4.5.4, Ubuntu 24.04/Jazzy/Kilted = 4.6.0):
        cv2.aruco.Dictionary_get(...), cv2.aruco.DetectorParameters_create(),
        cv2.aruco.detectMarkers(img, dict, parameters=...)
    - OpenCV >= 4.7 (pip opencv-contrib-python atual, OpenCV 5):
        cv2.aruco.getPredefinedDictionary(...), cv2.aruco.DetectorParameters(),
        cv2.aruco.ArucoDetector(dict, params).detectMarkers(img)
  Também a função estimatePoseSingleMarkers foi removida nas versões novas.
  Por isso, aqui NÃO usamos estimatePoseSingleMarkers: a pose é calculada
  com cv2.solvePnP (ver pose.py), que existe em todas as versões.

  Este arquivo esconde essas diferenças para o resto do código.
"""
import cv2
import numpy as np

_aruco = cv2.aruco
NEW_API = hasattr(_aruco, "ArucoDetector")


def get_dictionary(name: str):
    """Recebe o nome de um dicionário (ex.: 'DICT_4X4_50') e devolve o objeto."""
    if not hasattr(_aruco, name):
        validos = [n for n in dir(_aruco) if n.startswith("DICT_")]
        raise ValueError(f"Dicionário '{name}' não existe. Opções: {validos}")
    dict_id = getattr(_aruco, name)
    if hasattr(_aruco, "getPredefinedDictionary"):
        return _aruco.getPredefinedDictionary(dict_id)
    return _aruco.Dictionary_get(dict_id)  # API antiga


def make_detector_parameters(corner_refinement: str = "subpix"):
    """Cria os parâmetros do detector.

    corner_refinement:
      'none'    -> cantos com precisão de pixel inteiro (mais rápido)
      'subpix'  -> refino subpixel (recomendado para estimar pose)
      'contour' -> refino pelo contorno (útil com desfoque)
    """
    if NEW_API:
        params = _aruco.DetectorParameters()
    else:
        params = _aruco.DetectorParameters_create()

    metodos = {
        "none": _aruco.CORNER_REFINE_NONE,
        "subpix": _aruco.CORNER_REFINE_SUBPIX,
        "contour": _aruco.CORNER_REFINE_CONTOUR,
    }
    params.cornerRefinementMethod = metodos.get(corner_refinement, _aruco.CORNER_REFINE_SUBPIX)
    return params


class MarkerDetectorCompat:
    """Detector com a mesma interface em qualquer versão do OpenCV."""

    def __init__(self, dictionary_name: str = "DICT_4X4_50", corner_refinement: str = "subpix"):
        self.dictionary = get_dictionary(dictionary_name)
        self.params = make_detector_parameters(corner_refinement)
        self._detector = _aruco.ArucoDetector(self.dictionary, self.params) if NEW_API else None

    def detect(self, gray: np.ndarray):
        """Retorna (corners, ids). corners: lista de arrays (1,4,2); ids: array (N,1) ou None.

        Ordem dos 4 cantos de cada marcador (sempre a mesma):
            0 = superior-esquerdo, 1 = superior-direito,
            2 = inferior-direito,  3 = inferior-esquerdo
        """
        if NEW_API:
            corners, ids, _rejected = self._detector.detectMarkers(gray)
        else:
            corners, ids, _rejected = _aruco.detectMarkers(gray, self.dictionary, parameters=self.params)
        return corners, ids


def generate_marker_image(dictionary_name: str, marker_id: int, side_pixels: int) -> np.ndarray:
    """Gera a imagem (tons de cinza) de um marcador, incluindo a borda preta."""
    dictionary = get_dictionary(dictionary_name)
    if hasattr(_aruco, "generateImageMarker"):
        return _aruco.generateImageMarker(dictionary, marker_id, side_pixels)
    return _aruco.drawMarker(dictionary, marker_id, side_pixels)  # API antiga


def draw_detected(image: np.ndarray, corners, ids) -> None:
    """Desenha contornos e IDs dos marcadores na imagem (in-place)."""
    if ids is not None and len(ids) > 0:
        _aruco.drawDetectedMarkers(image, corners, ids)
