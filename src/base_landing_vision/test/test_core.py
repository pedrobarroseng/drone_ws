"""
Testes do núcleo de visão. Rode com:   python3 -m pytest test/ -v
(não precisa de ROS nem de câmera)
"""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from base_landing_vision.core.aruco_detection import ArucoBaseDetector  # noqa: E402
from base_landing_vision.core.color_detection import (  # noqa: E402
    ColorBaseDetector, HSVConfig, monocular_range_from_size)
from base_landing_vision.core.depth import (  # noqa: E402
    deproject, robust_depth_in_polygon)
from base_landing_vision.core.pose import (  # noqa: E402
    rotation_matrix_to_quaternion, rvec_to_quaternion)
from base_landing_vision.core.calibration_io import (  # noqa: E402
    load_calibration, save_calibration)
import synthetic as syn  # noqa: E402


def make_detector(**kw):
    det = ArucoBaseDetector("DICT_4X4_50", default_marker_length=0.15, **kw)
    det.set_calibration(syn.K, syn.D)
    return det


@pytest.mark.parametrize("dist_m", [0.5, 1.0, 2.0, 3.0, 5.0])
def test_aruco_distance_frontal(dist_m):
    rvec = syn.facing_camera_rvec()
    tvec = np.array([0.05, -0.03, dist_m])
    img, _ = syn.render_marker(7, 0.15, rvec, tvec)
    dets = make_detector().process(img)
    assert len(dets) == 1 and dets[0].marker_id == 7
    t = dets[0].pose.tvec.ravel()
    # erro relativo de profundidade < 2% em imagem perfeita
    assert abs(t[2] - dist_m) / dist_m < 0.02, t
    assert np.allclose(t[:2], tvec[:2], atol=0.02 * dist_m)
    assert dets[0].pose.reproj_error_px < 1.0


@pytest.mark.parametrize("tilt,yaw", [(0, 0), (0, 90), (0, 37), (30, 0), (-25, 45), (40, 120)])
def test_aruco_orientation(tilt, yaw):
    rvec = syn.facing_camera_rvec(tilt, yaw)
    tvec = np.array([0.0, 0.0, 1.0])
    img, _ = syn.render_marker(3, 0.15, rvec, tvec)
    det = make_detector().process(img)[0]
    q_true = rvec_to_quaternion(rvec)
    q_est = rvec_to_quaternion(det.pose.rvec)
    ang_err = np.degrees(2 * np.arccos(min(1.0, abs(float(q_true @ q_est)))))
    # De frente (tilt=0) é o caso do drone descendo: precisa estar certo!
    assert ang_err < 3.0, ang_err
    assert det.pose.reproj_error_px < 1.0, det.pose.reproj_error_px


def test_per_id_marker_length():
    """Mesmo desenho na imagem, tamanho físico declarado diferente => z escala junto."""
    rvec = syn.facing_camera_rvec()
    img, _ = syn.render_marker(1, 0.15, rvec, [0, 0, 2.0])
    det = make_detector(marker_lengths={1: 0.30}).process(img)[0]
    assert abs(det.pose.tvec[2, 0] - 4.0) < 0.1


def test_allowed_ids_filter():
    img, _ = syn.render_marker(9, 0.15, syn.facing_camera_rvec(), [0, 0, 1.0])
    assert make_detector(allowed_ids=[1, 2]).process(img) == []


def test_no_calibration_gives_no_pose():
    img, _ = syn.render_marker(4, 0.15, syn.facing_camera_rvec(), [0, 0, 1.0])
    det = ArucoBaseDetector("DICT_4X4_50").process(img)
    assert len(det) == 1 and det[0].pose is None


def test_depth_fusion_matches_pnp():
    rvec = syn.facing_camera_rvec(20, 10)
    tvec = np.array([0.1, 0.05, 2.5])
    img, _ = syn.render_marker(0, 0.15, rvec, tvec)
    depth = syn.depth_plane(rvec, tvec)
    det = make_detector().process(img)[0]
    z, n = robust_depth_in_polygon(depth, det.corners)
    assert n > 20 and abs(z - 2.5) < 0.02
    p = deproject(*det.center_px, z, syn.K)
    assert np.allclose(p, tvec, atol=0.03)


def test_quaternion_identity_and_norm():
    assert np.allclose(rotation_matrix_to_quaternion(np.eye(3)), [0, 0, 0, 1])
    for _ in range(20):
        rv = np.random.default_rng(_).normal(size=3)
        q = rvec_to_quaternion(rv)
        assert abs(np.linalg.norm(q) - 1) < 1e-9
        R1, _j = cv2.Rodrigues(rv)
        x, y, z, w = q
        R2 = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                       [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                       [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        assert np.allclose(R1, R2, atol=1e-9)


def test_color_detection_red_wraparound():
    img = np.full((480, 640, 3), 200, np.uint8)
    cv2.circle(img, (400, 200), 60, (0, 0, 220), -1)          # vermelho (BGR)
    cv2.rectangle(img, (50, 300), (150, 400), (220, 0, 0), -1)  # azul (distrator)
    cfg = HSVConfig(h_min=170, h_max=10, s_min=120, v_min=80, min_area_px=200,
                    min_circularity=0.8)
    cands, mask = ColorBaseDetector(cfg).process(img)
    assert len(cands) == 1
    cx, cy = cands[0].centroid
    assert abs(cx - 400) < 2 and abs(cy - 200) < 2
    assert cands[0].circularity > 0.85
    r = monocular_range_from_size(cands[0].equiv_diameter_px, 0.5, 900.0)
    assert abs(r - 900 * 0.5 / 120) < 0.1


def test_color_shape_filter_square():
    img = np.full((480, 640, 3), 255, np.uint8)
    cv2.rectangle(img, (100, 100), (220, 220), (0, 200, 0), -1)
    cv2.circle(img, (450, 300), 60, (0, 200, 0), -1)
    cfg = HSVConfig(h_min=45, h_max=75, s_min=100, v_min=80, vertices=4,
                    min_area_px=500, close_ksize=0, open_ksize=0)
    cands, _ = ColorBaseDetector(cfg).process(img)
    assert len(cands) == 1 and abs(cands[0].centroid[0] - 160) < 2


def test_calibration_roundtrip(tmp_path):
    p = tmp_path / "cam.yaml"
    save_calibration(str(p), 640, 480, syn.K, [0.1, -0.2, 0.001, 0.002, 0.05])
    c = load_calibration(str(p))
    assert np.allclose(c.K, syn.K) and c.D.shape == (5,)
    s = c.scaled(1280, 960)
    assert np.isclose(s.K[0, 0], 1800) and np.isclose(s.K[1, 2], 720)


def test_marker_frame_axes_point_the_right_way():
    """Marcador de frente: x do marcador -> direita na imagem, y -> CIMA, z -> câmera."""
    img, _ = syn.render_marker(5, 0.15, syn.facing_camera_rvec(), [0, 0, 1.0])
    det = make_detector().process(img)[0]
    R, _ = cv2.Rodrigues(det.pose.rvec)
    assert R[0, 0] > 0.99       # x_marcador ~ +x câmera (direita)
    assert R[1, 1] < -0.99      # y_marcador ~ -y câmera (cima na imagem)
    assert R[2, 2] < -0.99      # z_marcador ~ -z câmera (aponta para a câmera)


def test_reproj_error_gate():
    img, _ = syn.render_marker(5, 0.15, syn.facing_camera_rvec(20, 0), [0, 0, 1.0])
    det = make_detector(max_reproj_error_px=1e-9).process(img)[0]
    assert det.pose is None


def test_subpix_window_adapts_to_tilted_board():
    """Bug de 13/10: janela fixa de 11 px estragava fotos com o tabuleiro inclinado."""
    from base_landing_vision.tools.calibrate_camera import subpix_window
    cols, rows = 9, 6
    xs, ys = np.meshgrid(np.arange(cols) * 30.0, np.arange(rows) * 30.0)
    frontal = np.stack([xs, ys], -1).reshape(-1, 1, 2).astype(np.float32)
    tilted = frontal.copy(); tilted[:, 0, 1] *= 0.3     # linhas a 9 px umas das outras
    assert subpix_window(frontal, cols, rows) == 11
    assert subpix_window(tilted, cols, rows) <= 4
