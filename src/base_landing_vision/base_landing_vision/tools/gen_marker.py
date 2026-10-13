"""
Gera marcadores ArUco prontos para imprimir em TAMANHO REAL.

    ros2 run base_landing_vision gen_marker --id 0 --size-mm 150
    ros2 run base_landing_vision gen_marker --id 0 1 2 --size-mm 100 --dict DICT_5X5_100

IMPORTANTE:
  * Imprima em escala 100% ("tamanho real", sem "ajustar à página").
  * Depois MEÇA com régua o lado do quadrado PRETO e use esse valor em
    marker_length (em metros). Um erro de 2% no tamanho vira 2% de erro na distância!
  * A margem branca ao redor (zona quieta) é obrigatória para a detecção.
  * Cole numa superfície rígida e plana: papel curvado distorce a pose.
"""
import argparse
import os

import cv2
import numpy as np

from base_landing_vision.core.aruco_compat import generate_marker_image


def make_sheet(dictionary, marker_id, size_mm, dpi, margin_mm):
    px_per_mm = dpi / 25.4
    side = int(round(size_mm * px_per_mm))
    margin = int(round(margin_mm * px_per_mm))
    marker = generate_marker_image(dictionary, marker_id, side)
    label_h = int(round(8 * px_per_mm))
    sheet = np.full((side + 2 * margin + label_h, side + 2 * margin), 255, np.uint8)
    sheet[margin:margin + side, margin:margin + side] = marker
    txt = f"{dictionary} id={marker_id} lado={size_mm:.0f}mm (medir o quadrado preto)"
    scale = max(0.4, side / 900)
    cv2.putText(sheet, txt, (margin, margin + side + int(label_h * 0.8)),
                cv2.FONT_HERSHEY_SIMPLEX, scale, 0, max(1, int(scale * 2)))
    return sheet


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dict", default="DICT_4X4_50")
    ap.add_argument("--id", type=int, nargs="+", default=[0])
    ap.add_argument("--size-mm", type=float, default=150.0, help="lado do quadrado preto")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--margin-mm", type=float, default=20.0)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    for i in a.id:
        img = make_sheet(a.dict, i, a.size_mm, a.dpi, a.margin_mm)
        path = os.path.join(a.out, f"aruco_{a.dict}_id{i}_{a.size_mm:.0f}mm.png")
        try:  # grava o DPI no arquivo, para a impressora respeitar o tamanho
            from PIL import Image
            Image.fromarray(img).save(path, dpi=(a.dpi, a.dpi))
        except ImportError:
            cv2.imwrite(path, img)
            print("(PIL ausente: DPI não gravado no PNG; confira o tamanho na impressão)")
        print(f"Gerado: {path}")


if __name__ == "__main__":
    main()
