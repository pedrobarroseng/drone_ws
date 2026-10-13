"""
Ajuste interativo de limiares HSV com controles deslizantes (sem ROS).

    ros2 run base_landing_vision hsv_tuner --source 0          # webcam
    ros2 run base_landing_vision hsv_tuner --source foto.png   # imagem
    ros2 run base_landing_vision hsv_tuner --source video.mp4  # vídeo gravado

Teclas: P = imprime os parâmetros em YAML (cole em config/color_base.yaml)
        S = salva quadro atual   |   Q = sair

Dica: clique na imagem para ver o HSV daquele pixel no terminal.
Dica 2: grave um vídeo do local de prova e ajuste em cima dele — os limiares
calibrados numa sala costumam falhar em outra (risco citado no relatório).
"""
import argparse

import cv2

from base_landing_vision.core.color_detection import ColorBaseDetector, HSVConfig

WIN = "hsv_tuner"
BARS = [("h_min", 0, 179), ("h_max", 179, 179), ("s_min", 100, 255), ("s_max", 255, 255),
        ("v_min", 80, 255), ("v_max", 255, 255), ("open_ksize", 5, 31), ("close_ksize", 9, 51),
        ("min_area_px/10", 40, 5000), ("min_circ_x100", 0, 100), ("vertices", 0, 12)]


def read_cfg():
    g = lambda n: cv2.getTrackbarPos(n, WIN)  # noqa: E731
    return HSVConfig(h_min=g("h_min"), h_max=g("h_max"), s_min=g("s_min"), s_max=g("s_max"),
                     v_min=g("v_min"), v_max=g("v_max"), open_ksize=g("open_ksize"),
                     close_ksize=g("close_ksize"), min_area_px=g("min_area_px/10") * 10,
                     min_circularity=g("min_circ_x100") / 100.0, vertices=g("vertices"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0")
    ap.add_argument("--width", type=int, default=640)
    a = ap.parse_args()

    still = None
    cap = None
    if a.source.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
        still = cv2.imread(a.source)
    else:
        cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    for name, val, mx in BARS:
        cv2.createTrackbar(name, WIN, val, mx, lambda _x: None)

    state = {"hsv": None}

    def on_click(event, x, y, _f, _p):
        if event == cv2.EVENT_LBUTTONDOWN and state["hsv"] is not None:
            h, s, v = state["hsv"][y % state["hsv"].shape[0], x % state["hsv"].shape[1]]
            print(f"pixel ({x},{y}) -> H={h} S={s} V={v}")
    cv2.setMouseCallback(WIN, on_click)

    frame = still
    while True:
        if cap is not None:
            ok, f = cap.read()
            if not ok:  # vídeo acabou -> volta ao início
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0); continue
            frame = f
        scale = a.width / frame.shape[1]
        small = cv2.resize(frame, None, fx=scale, fy=scale)
        state["hsv"] = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        cfg = read_cfg()
        cands, mask = ColorBaseDetector(cfg).process(small)
        vis = ColorBaseDetector.draw(small, cands)
        both = cv2.hconcat([vis, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])
        cv2.imshow(WIN, both)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("q"):
            break
        if k == ord("p"):
            print("\n# --- cole em config/color_base.yaml (ros__parameters) ---")
            for key, val in cfg.__dict__.items():
                print(f"    {key}: {val}")
            print("# (min_area_px está na escala da janela; reescale para a resolução real)")
        if k == ord("s"):
            cv2.imwrite("hsv_frame.png", frame); print("salvo hsv_frame.png")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
