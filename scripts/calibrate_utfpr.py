"""UTFPR kamerası için kalibrasyon (homografi) — sadece ayar seti (Set01) kullanılır.

Adımlar:
  1. Araçsız karelerin medyanından temiz bir yol görüntüsü (arka plan) çıkarılır.
  2. Beyaz şerit çizgileri (orta şeridin iki kenarı) ve durma çizgisinin eğimi otomatik bulunur.
  3. Bu çizgilerle durma çizgisine paralel iki satır bir dikdörtgen oluşturur (4 köşe -> homografi).
  4. Dikdörtgenin genişliği = şerit genişliği: plaka genişliği (0,40 m) ile pikselden metreye çevrilir.
  5. Dikdörtgenin uzunluğu: döngü izleri görüntüde seçilemediği için Set01'deki araçların döngü
     hızlarından tek parametre (ölçek) olarak bulunur. Test setleri (Set02–05) bu adımda kullanılmaz.
  6. Doğrulama: şerit çizgilerinin kuş bakışında paralelliği ve sağ şeridin genişlik tutarlılığı.

Örnek:
    python scripts/calibrate_utfpr.py --config configs/utfpr.yaml --set Set01
Önce: python scripts/track_video.py --config configs/utfpr.yaml --set Set01
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hiztahmini.calibration import (Calibration, birds_eye, fit_lane_line, fit_stop_line_slope,  # noqa: E402
                                    homography_from_points, rectangle_from_lane_lines, rectangle_world,
                                    to_world, white_mask)
from hiztahmini.config import load_config, repo_path  # noqa: E402
from hiztahmini.pipeline import add_world_coords, compute_speeds, evaluate_against_gt  # noqa: E402
from hiztahmini.utfpr import load_gt  # noqa: E402
from hiztahmini.video_io import VideoReader  # noqa: E402
from hiztahmini.visualize import save_image  # noqa: E402

L0 = 10.0  # geçici dikdörtgen uzunluğu (m); ölçek bulunduktan sonra gerçek değeriyle değiştirilir


def background(video: str, fps: float, tracks: pd.DataFrame, n_max: int = 60) -> np.ndarray:
    busy = set(tracks[tracks.y2 > 250].kare.unique())
    frames = []
    with VideoReader(video, fps=fps) as r:
        for idx, _, f in r:
            if idx % 10 == 0 and idx not in busy:
                frames.append(f)
            if len(frames) >= n_max:
                break
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", default="Set01")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    v, c, s = cfg["video"], cfg["calibration"], cfg["speed"]
    out = ROOT / cfg["output"]["dir"] / "kalibrasyon"
    out.mkdir(parents=True, exist_ok=True)

    tracks = pd.read_csv(ROOT / cfg["output"]["dir"] / Path(v["path"]).stem / "izler.csv")
    gt, _ = load_gt(v["gt_xml"])

    # 1-2. arka plan, şerit çizgileri, durma çizgisi
    bg = background(v["path"], v["fps"], tracks)
    save_image(out / "arka_plan.jpg", bg)
    m = white_mask(bg)
    y_near = c["rect_rows"][1]
    left = fit_lane_line(m, tuple(map(tuple, c["left_line_guess"])), (340, y_near + 15))
    right = fit_lane_line(m, tuple(map(tuple, c["right_line_guess"])), (340, y_near + 15))
    slope = fit_stop_line_slope(m, tuple(c["stop_line_guess_y"]), (200, 1850))
    print(f"Sol çizgi  x = {left[0]:.4f}*y + {left[1]:.1f}   (artık {left[2]:.2f} px)")
    print(f"Sağ çizgi  x = {right[0]:.4f}*y + {right[1]:.1f}   (artık {right[2]:.2f} px)")
    print(f"Durma çizgisi eğimi dy/dx = {slope:.4f}")

    # 4. şerit genişliği (plaka ölçeğiyle)
    lane2 = [g for g in gt if g.lane == 2]
    pw = float(np.median([g.plate_xywh[2] for g in lane2]))
    py = float(np.median([g.plate_center[1] for g in lane2]))
    lane_px = (right[0] * py + right[1]) - (left[0] * py + left[1])
    width = lane_px * c["plate_width_m"] / pw
    print(f"Şerit genişliği: {lane_px:.0f} px / plaka {pw:.0f} px x {c['plate_width_m']} m = {width:.2f} m")

    img_pts = rectangle_from_lane_lines(left[:2], right[:2], slope, *c["rect_rows"])

    # 5. uzunluk ölçeği (Set01 döngü hızları)
    def run(length: float):
        H = homography_from_points(img_pts, rectangle_world(width, length))
        df = add_world_coords(tracks, H)
        veh, _ = compute_speeds(df, v["fps"], s)
        res, st = evaluate_against_gt(gt, df, veh)
        return H, res, st

    _, res0, _ = run(L0)
    ok = res0.tahmin_kmh.notna()
    k = float(np.median(res0.gercek_kmh[ok] / res0.tahmin_kmh[ok]))
    length = L0 * k
    H, res, st = run(length)
    print(f"Ölçek k = {k:.4f}  ->  dikdörtgen uzunluğu {length:.2f} m")
    print(f"Set01 (ayar seti) MAE = {st['MAE']:.2f} km/sa, RMSE = {st['RMSE']:.2f}, n = {st['n']}")

    # Şerit başına ölçek (deney için)
    lane_k = {}
    for ln, g in res.groupby("serit"):
        gg = g[g.tahmin_kmh.notna()]
        lane_k[int(ln)] = float(np.median(gg.gercek_kmh / gg.tahmin_kmh))

    # 6. doğrulama: kalibrasyonda KULLANILMAYAN üçüncü şerit çizgisi (sağ şeridin dış çizgisi)
    #    kuş bakışında diğerlerine paralel olmalı ve sağ şeridin genişliği her yerde aynı çıkmalı.
    def line_angle(p: np.ndarray, q: np.ndarray) -> float:
        """İki doğru parçası arasındaki açı (derece, 0–90)."""
        a, b = p[-1] - p[0], q[-1] - q[0]
        cos = abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.degrees(np.arccos(min(1.0, cos))))
    try:
        third = fit_lane_line(m, ((1564, 330), (1920, 805)), (340, 800))
        r3 = np.array([350, 450, 550, 650, 750])
        p3 = to_world(H, np.c_[third[0] * r3 + third[1], r3])
        pr = to_world(H, np.c_[right[0] * r3 + right[1], r3])
        w3 = p3[:, 0] - pr[:, 0]
        lane3 = dict(genislik_ort_m=round(float(w3.mean()), 3), genislik_std_m=round(float(w3.std()), 3),
                     genislik_min_m=round(float(w3.min()), 3), genislik_maks_m=round(float(w3.max()), 3),
                     paralellik_sapmasi_derece=round(line_angle(p3, pr), 3),
                     olculen_uzunluk_m=round(float(abs(p3[-1, 1] - p3[0, 1])), 2), cizgi_artik_px=round(third[2], 2))
    except ValueError:
        lane3 = None
    print(f"Doğrulama (bağımsız 3. çizgi): {lane3}")

    info = dict(set=args.set, serit_genisligi_m=round(width, 3), dikdortgen_uzunlugu_m=round(length, 3),
                olcek_k=round(k, 4), serit_basina_olcek=lane_k, sol_cizgi=left, sag_cizgi=right,
                durma_egimi=slope, satirlar=c["rect_rows"], plaka_px=pw,
                dogrulama=dict(ucuncu_cizgi=lane3,
                               set01_MAE=round(st["MAE"], 3), set01_RMSE=round(st["RMSE"], 3)))
    Calibration(H, img_pts, rectangle_world(width, length), info).save(repo_path(c["file"]))
    (out / "kalibrasyon_ozet.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    # görseller: dikdörtgen + kuş bakışı
    ov = bg.copy()
    cv2.polylines(ov, [img_pts.astype(np.int32).reshape(-1, 1, 2)], True, (0, 0, 255), 3)
    for line in (left, right):
        cv2.line(ov, (int(line[0] * 250 + line[1]), 250), (int(line[0] * 1080 + line[1]), 1080), (0, 255, 255), 1)
    y0, y1 = s["roi_y_px"]
    cv2.rectangle(ov, (0, y0), (1919, y1), (0, 255, 0), 2)
    save_image(out / "kalibrasyon_dikdortgen.jpg", ov)
    save_image(out / "kus_bakisi.jpg", birds_eye(bg, H, (-4.5, 7.5), (-1.0, 14.0), 40))
    print("Kaydedildi:", repo_path(c["file"]), "ve", out)


if __name__ == "__main__":
    main()
