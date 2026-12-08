"""Videoda araçları tespit edip takip eder; izler.csv ve isteğe bağlı takip videosu üretir.

Örnek:
    python scripts/track_video.py --config configs/utfpr.yaml --set Set01 --save-video
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hiztahmini.config import load_config  # noqa: E402
from hiztahmini.pipeline import run_tracking  # noqa: E402
from hiztahmini.video_io import VideoReader  # noqa: E402
from hiztahmini.visualize import TrackDrawer  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", default=None, help="UTFPR seti, ör. Set02 (config içindeki {set} doldurulur)")
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--weights", default=None, help="config'teki modeli geçersiz kılar")
    ap.add_argument("--imgsz", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    if args.weights:
        cfg["detector"]["weights"] = args.weights
    if args.imgsz:
        cfg["detector"]["imgsz"] = args.imgsz
    v = cfg["video"]
    with VideoReader(v["path"], fps=v.get("fps")) as r:
        info = r.info
    print(f"Video: {info.width}x{info.height}, FPS={info.fps} ({info.fps_source}), kare={info.frame_count}")

    out_dir = ROOT / cfg["output"]["dir"] / Path(v["path"]).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    writer, drawer, on_frame = None, TrackDrawer(), None
    if args.save_video:
        writer = cv2.VideoWriter(str(out_dir / "takip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 info.fps, (info.width, info.height))
        on_frame = lambda idx, frame, tr: writer.write(drawer.draw(frame, tr.xyxy, tr.ids, tr.cls))  # noqa: E731

    df, elapsed, n = run_tracking(cfg, args.start_frame, args.max_frames, on_frame)
    if writer is not None:
        writer.release()
    df.to_csv(out_dir / "izler.csv", index=False)
    n_ids = df["id"].nunique() if len(df) else 0
    print(f"{n} kare, {elapsed:.1f} sn, ortalama {n / elapsed:.1f} FPS (video yazma dahil: {args.save_video})")
    print(f"Farklı araç kimliği: {n_ids}  ->  {out_dir}")


if __name__ == "__main__":
    main()
