"""Uçtan uca sistem: video -> tespit + takip -> piksel->metre -> hız -> CSV (+ hız videosu, + değerlendirme).

Örnekler:
    # Set02'yi işle (izler.csv varsa yeniden takip yapılmaz), gerçek hızlarla karşılaştır
    python scripts/run_pipeline.py --config configs/utfpr.yaml --set Set02
    # 60 saniyelik hız gösterimli video üret
    python scripts/run_pipeline.py --config configs/utfpr.yaml --set Set02 --save-video --video-seconds 60

Çıktılar (outputs/<video>/): izler.csv, araclar.csv, anlik_hizlar.csv, degerlendirme.csv, ozet.json, hiz.mp4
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

from hiztahmini.calibration import Calibration  # noqa: E402
from hiztahmini.config import load_config, repo_path  # noqa: E402
from hiztahmini.pipeline import add_world_coords, compute_speeds, evaluate_against_gt, run_tracking  # noqa: E402
from hiztahmini.utfpr import load_gt  # noqa: E402
from hiztahmini.video_io import VideoReader  # noqa: E402
from hiztahmini.visualize import SpeedDrawer  # noqa: E402


def render_video(cfg, df, veh, inst, out_path, start, n_frames):
    """Hız gösterimli video. Araç ROI'deyken o ana kadarki hızların medyanı (*), ROI'den çıkınca kesin hız."""
    s = cfg["speed"]
    final = veh.set_index("id")["hiz_kmh"].to_dict()
    inst = inst.sort_values(["id", "kare"])
    roi_inst = inst[inst.roi & inst.anlik_kmh.notna()]
    last_roi = roi_inst.groupby("id").kare.max().to_dict()
    by_id = {k: g for k, g in roi_inst.groupby("id")}
    boxes_by_frame = {k: g for k, g in df.groupby("kare")}
    drawer = SpeedDrawer(s["limit_kmh"], tuple(s["roi_y_px"]))
    with VideoReader(cfg["video"]["path"], fps=cfg["video"]["fps"], start_frame=start, max_frames=n_frames) as r:
        w = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), r.info.fps, (r.info.width, r.info.height))
        for idx, t, frame in r:
            boxes = []
            g = boxes_by_frame.get(idx)
            if g is not None:
                for row in g.itertuples():
                    tid = int(row.id)
                    if tid in last_roi and idx > last_roi[tid]:
                        spd, fin = final.get(tid, np.nan), True
                    elif tid in by_id:
                        seen = by_id[tid][by_id[tid].kare <= idx].anlik_kmh
                        spd, fin = (float(seen.median()) if len(seen) else np.nan), False
                    else:
                        spd, fin = np.nan, False
                    boxes.append((row.x1, row.y1, row.x2, row.y2, tid, spd, fin))
            header = f"PikselRadar | t = {t:6.1f} s | sinir {s['limit_kmh']} km/sa"
            w.write(drawer.draw(frame, boxes, header))
        w.release()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", default=None)
    ap.add_argument("--retrack", action="store_true", help="izler.csv olsa bile takibi yeniden yap")
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--video-start", type=float, default=0.0, help="hız videosunun başlangıcı (s)")
    ap.add_argument("--video-seconds", type=float, default=None, help="hız videosunun uzunluğu (s)")
    ap.add_argument("--video", default=None, help="config'teki video yerine bu dosya (ör. demo parçası)")
    ap.add_argument("--gt", default=None, help="gerçek hız XML'i (verilmezse videonun yanındaki aynı adlı .xml)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    v, s = cfg["video"], cfg["speed"]
    if args.video:
        v["path"] = args.video
        xml = Path(args.gt) if args.gt else Path(args.video).with_suffix(".xml")
        v["gt_xml"] = str(xml) if xml.exists() else None
    out = ROOT / cfg["output"]["dir"] / Path(v["path"]).stem
    out.mkdir(parents=True, exist_ok=True)

    # 1–3: tespit + takip
    trk_csv = out / "izler.csv"
    if trk_csv.exists() and not args.retrack:
        tracks = pd.read_csv(trk_csv)
        print(f"İzler okundu: {trk_csv} ({tracks.id.nunique()} iz)")
    else:
        tracks, el, n = run_tracking(cfg)
        tracks.to_csv(trk_csv, index=False)
        print(f"Takip: {n} kare, {n / el:.1f} FPS")

    # 4: kalibrasyon (piksel -> metre)
    cal = Calibration.load(repo_path(cfg["calibration"]["file"]))
    df = add_world_coords(tracks, cal.H)

    # 5: hız
    veh, inst = compute_speeds(df, v["fps"], s)
    veh.to_csv(out / "araclar.csv", index=False)
    inst.round(3).to_csv(out / "anlik_hizlar.csv", index=False)
    ok = veh.gecerli
    print(f"Hızı ölçülen araç: {ok.sum()} / {len(veh)} iz;  hız sınırını ({s['limit_kmh']} km/sa) aşan: {veh.ihlal.sum()}")

    # 7: değerlendirme (yer gerçeği varsa)
    summary = dict(video=Path(v["path"]).name, iz=int(len(veh)), hizi_olculen=int(ok.sum()), ihlal=int(veh.ihlal.sum()))
    gt_path = v.get("gt_xml")
    if gt_path and Path(gt_path).exists():
        gt, _ = load_gt(gt_path)
        res, st = evaluate_against_gt(gt, df, veh)
        res.to_csv(out / "degerlendirme.csv", index=False)
        summary.update(st)
        print(f"Yer gerçeği: {st['gt_arac']} araç, eşleşen {st['eslesen']}, hızı ölçülen {st['hiz_olculen']}")
        print(f"MAE = {st['MAE']:.2f} km/sa   RMSE = {st['RMSE']:.2f}   ortalama hata = {st['ortalama_hata']:+.2f}   "
              f"|hata| <= 5 km/sa: %{100 * st['oran_5kmh']:.1f}")
    (out / "ozet.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 6: hız gösterimli video
    if args.save_video:
        start = int(args.video_start * v["fps"])
        n = int(args.video_seconds * v["fps"]) if args.video_seconds else None
        render_video(cfg, df, veh, inst, out / "hiz.mp4", start, n)
        print("Video:", out / "hiz.mp4")


if __name__ == "__main__":
    main()
