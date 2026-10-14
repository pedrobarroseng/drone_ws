"""
Calibração intrínseca de câmera com tabuleiro de xadrez — só OpenCV, sem ROS.

(O jeito "oficial" no ROS é:
    ros2 run camera_calibration cameracalibrator --size 9x6 --square 0.025 \
        --ros-args -r image:=/webcam/image_raw -p camera:=/webcam
 Este script faz a mesma coisa, mas de forma explícita, para você entender.)

O QUE A CALIBRAÇÃO ENCONTRA
  K = [[fx, 0, cx],      fx, fy: distância focal em PIXELS
       [0, fy, cy],      cx, cy: ponto principal (onde o eixo óptico fura a imagem)
       [0,  0,  1]]
  D = [k1, k2, p1, p2, k3]  distorção radial (k) e tangencial (p)

USO
  1) Ao vivo com a webcam (ESPAÇO salva quadro, C calibra, Q sai):
       ros2 run base_landing_vision calibrate_camera --camera 0 --cols 9 --rows 6 --square 0.025
  2) A partir de uma pasta de fotos:
       ros2 run base_landing_vision calibrate_camera --images ./fotos --cols 9 --rows 6 --square 0.025

  --cols/--rows = número de CANTOS INTERNOS (um tabuleiro 10x7 casas tem 9x6 cantos).
  --square = lado da casa em METROS (meça a impressão!).

DICAS PARA UMA BOA CALIBRAÇÃO
  * 20–40 imagens, tabuleiro inclinado em vários ângulos, perto e longe,
    cobrindo TODA a imagem (principalmente os cantos, onde a distorção é maior).
  * Erro RMS de reprojeção bom: < 0.5 px. Acima de 1 px, refaça.
  * Calibre na MESMA resolução que vai usar no nó.
"""
import argparse
import glob
import os

import cv2
import numpy as np

from base_landing_vision.core.calibration_io import save_calibration

CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)


def board_points(cols, rows, square):
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    return objp


def subpix_window(corners, cols, rows):
    """Meia-largura da janela de refinamento subpixel, ADAPTADA ao tabuleiro.

    O cornerSubPix procura o canto exato numa janela em volta da estimativa.
    Se a janela for maior que o espaço entre dois cantos vizinhos, ele pode
    "puxar" o canto para o vizinho. Com o tabuleiro inclinado, as linhas de
    cantos ficam muito próximas (8–10 px), e uma janela fixa de ±11 px
    estragava justamente essas fotos (bug encontrado nas fotos de 13/10:
    RMS 1,43 px com janela fixa, 0,17 px com janela adaptada).
    Regra usada: 40% da menor distância entre cantos vizinhos, entre 2 e 11 px.
    """
    P = corners.reshape(rows, cols, 2)
    d_rows = np.linalg.norm(np.diff(P, axis=0), axis=2).min()
    d_cols = np.linalg.norm(np.diff(P, axis=1), axis=2).min()
    return int(np.clip(0.4 * min(d_rows, d_cols), 2, 11))


def find_corners(gray, cols, rows):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
    ok, corners = cv2.findChessboardCorners(gray, (cols, rows), flags)
    if ok:
        w = subpix_window(corners, cols, rows)
        corners = cv2.cornerSubPix(gray, corners, (w, w), (-1, -1), CRITERIA)
    return ok, corners


def calibrate(obj_list, img_list, size, use_k3=False):
    # k3 (3º termo da distorção radial) só ajuda em lentes grande-angulares.
    # Numa webcam comum ele tende a "inventar" valores grandes (sobreajuste),
    # então por padrão fica travado em zero.
    flags = 0 if use_k3 else cv2.CALIB_FIX_K3
    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(obj_list, img_list, size, None, None, flags=flags)
    per_view = []
    for o, i, r, t in zip(obj_list, img_list, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, D)
        # reshape(-1, 2): o formato dos cantos muda entre versões do OpenCV ((N,1,2) ou (N,2))
        diff = proj.reshape(-1, 2) - np.asarray(i).reshape(-1, 2)
        per_view.append(float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))))
    return rms, K, D, per_view


def report(rms, K, D, per_view, size):
    print("\n========== RESULTADO ==========")
    print(f"Resolução: {size[0]}x{size[1]}   imagens usadas: {len(per_view)}")
    print(f"Erro RMS de reprojeção: {rms:.3f} px  ({'bom' if rms < 0.5 else 'aceitável' if rms < 1 else 'RUIM - refaça'})")
    print(f"fx={K[0,0]:.2f} fy={K[1,1]:.2f} cx={K[0,2]:.2f} cy={K[1,2]:.2f}")
    print(f"D={np.round(D.ravel(), 5).tolist()}")
    fov_h = 2 * np.degrees(np.arctan(size[0] / (2 * K[0, 0])))
    fov_v = 2 * np.degrees(np.arctan(size[1] / (2 * K[1, 1])))
    print(f"Campo de visão aproximado: {fov_h:.1f}° (H) x {fov_v:.1f}° (V)")
    worst = np.argsort(per_view)[::-1][:3]
    print("Piores imagens (índice: erro px):", [(int(i), round(per_view[i], 3)) for i in worst])


def run_live(a):
    cap = cv2.VideoCapture(int(a.camera) if str(a.camera).isdigit() else a.camera)
    if not cap.isOpened():
        print("ERRO: não consegui abrir a câmera. Ela pode estar sendo usada por outro programa\n"
              "(ex.: o webcam_node). Feche-o e confira com:  fuser -v /dev/video0")
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    objp = board_points(a.cols, a.rows, a.square)
    obj_list, img_list, size = [], [], None
    os.makedirs(a.save_dir, exist_ok=True)
    print("ESPAÇO = salvar quadro | C = calibrar | Q = sair")
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        found, corners = find_corners(gray, a.cols, a.rows)
        vis = frame.copy()
        if found:
            cv2.drawChessboardCorners(vis, (a.cols, a.rows), corners, found)
        cv2.putText(vis, f"salvas: {len(img_list)}  {'TABULEIRO OK' if found else 'procurando...'}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if found else (0, 0, 255), 2)
        cv2.imshow("calibracao", vis)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("C"), ord("Q")):          # aceita Caps Lock ligado
            k = k + 32
        if k == ord(" ") and found:
            obj_list.append(objp); img_list.append(corners)
            cv2.imwrite(os.path.join(a.save_dir, f"calib_{len(img_list):03d}.png"), frame)
        elif k == ord("c"):
            if len(img_list) >= 8:
                break
            print(f"Só {len(img_list)} fotos salvas: são necessárias pelo menos 8 (ideal 20+).")
        elif k == ord("q"):
            cap.release(); cv2.destroyAllWindows()
            return None
    cap.release(); cv2.destroyAllWindows()
    return obj_list, img_list, size


def run_folder(a):
    objp = board_points(a.cols, a.rows, a.square)
    obj_list, img_list, size = [], [], None
    files = sorted(glob.glob(os.path.join(a.images, "*.png")) + glob.glob(os.path.join(a.images, "*.jpg")))
    for f in files:
        gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if size is None:
            size = gray.shape[::-1]
        elif gray.shape[::-1] != size:
            print(f"ignorando {f}: resolução diferente"); continue
        ok, corners = find_corners(gray, a.cols, a.rows)
        print(f"{'OK ' if ok else '-- '} {f}")
        if ok:
            obj_list.append(objp); img_list.append(corners)
    return obj_list, img_list, size


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="0")
    ap.add_argument("--images", default="")
    ap.add_argument("--cols", type=int, default=9)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--square", type=float, default=0.025)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--save-dir", default="calib_imgs")
    ap.add_argument("--out", default="webcam_calibration.yaml")
    ap.add_argument("--name", default="webcam")
    ap.add_argument("--k3", action="store_true", help="estima também k3 (só para lentes grande-angulares)")
    a = ap.parse_args()

    res = run_folder(a) if a.images else run_live(a)
    if not res or len(res[1]) < 8:
        print("Imagens insuficientes (mínimo 8, ideal 20+)."); return
    obj_list, img_list, size = res
    rms, K, D, per_view = calibrate(obj_list, img_list, size, use_k3=a.k3)
    report(rms, K, D, per_view, size)
    save_calibration(a.out, size[0], size[1], K, D, a.name,
                     [f"RMS de reprojecao = {rms:.4f} px, {len(img_list)} imagens, "
                      f"tabuleiro {a.cols}x{a.rows} cantos, casa {a.square} m"])
    print(f"\nSalvo em {a.out}  -> use em calibration_file:={os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
