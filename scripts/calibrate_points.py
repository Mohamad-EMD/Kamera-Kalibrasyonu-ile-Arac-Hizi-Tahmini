"""Genel 4 nokta kalibrasyon aracı (FG-2): herhangi bir sabit kamera videosu için.

Videonun ilk karesi açılır; yol üzerinde gerçek ölçüleri bilinen bir dikdörtgenin 4 köşesine
sırayla tıklanır (uzak-sol, uzak-sağ, yakın-sağ, yakın-sol). Ardından dikdörtgenin genişliği ve
uzunluğu (metre) girilir. Homografi hesaplanıp YAML olarak kaydedilir ve kuş bakışı önizleme gösterilir.

Tuşlar: sol tık = nokta, Backspace = son noktayı sil, Enter = bitir, Esc = iptal.

Örnek:
    python scripts/calibrate_points.py --video C:/veri/demo/vehicles.mp4 --out configs/kalibrasyon_demo.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hiztahmini.calibration import Calibration, birds_eye, homography_from_points, rectangle_world  # noqa: E402

NAMES = ["uzak-sol", "uzak-sağ", "yakın-sağ", "yakın-sol"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--width-m", type=float, default=None)
    ap.add_argument("--length-m", type=float, default=None)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    for _ in range(args.frame + 1):
        ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("Kare okunamadı")
    scale = min(1.0, 1600 / frame.shape[1])
    view = cv2.resize(frame, None, fx=scale, fy=scale)
    pts: list[tuple[float, float]] = []

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x / scale, y / scale))

    win = "Kalibrasyon: 4 köşeye tıklayın (Enter=bitir)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        img = view.copy()
        for i, (x, y) in enumerate(pts):
            cv2.circle(img, (int(x * scale), int(y * scale)), 6, (0, 0, 255), -1)
            cv2.putText(img, NAMES[i], (int(x * scale) + 8, int(y * scale) - 8), 0, 0.6, (0, 0, 255), 2)
        if len(pts) == 4:
            cv2.polylines(img, [(np.array(pts) * scale).astype(np.int32)], True, (0, 255, 0), 2)
        msg = f"Sıradaki: {NAMES[len(pts)]}" if len(pts) < 4 else "Enter ile bitirin"
        cv2.putText(img, msg, (10, 30), 0, 0.8, (0, 255, 255), 2)
        cv2.imshow(win, img)
        k = cv2.waitKey(20) & 0xFF
        if k == 27:
            raise SystemExit("İptal edildi")
        if k == 8 and pts:
            pts.pop()
        if k == 13 and len(pts) == 4:
            break
    cv2.destroyAllWindows()

    w = args.width_m or float(input("Dikdörtgen genişliği (m, yola dik): "))
    length = args.length_m or float(input("Dikdörtgen uzunluğu (m, yol boyunca): "))
    img_pts = np.array(pts)
    H = homography_from_points(img_pts, rectangle_world(w, length))
    Calibration(H, img_pts, rectangle_world(w, length), dict(kaynak=args.video, yontem="4 nokta tıklama")).save(args.out)
    print("Kaydedildi:", args.out)
    cv2.imshow("Kuş bakışı önizleme (bir tuşa basın)", birds_eye(frame, H, (-w, 2 * w), (-2, length * 3), 30))
    cv2.waitKey(0)


if __name__ == "__main__":
    main()
