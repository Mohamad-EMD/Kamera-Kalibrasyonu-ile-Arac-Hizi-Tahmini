"""Modülleri birbirine bağlayan yardımcılar: izler -> metre -> hız -> değerlendirme.

Modüller (tespit, takip, kalibrasyon, hız) birbirini bilmez; aralarındaki veri burada aktarılır (KG-4).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .calibration import to_world
from .evaluate import error_stats, match_gt_to_tracks
from .speed import vehicle_speed
from .utfpr import GTVehicle


def add_world_coords(tracks: pd.DataFrame, H: np.ndarray) -> pd.DataFrame:
    """Her kutunun alt-orta noktasını (u, v) yol düzleminde (X, Y) metreye çevirir."""
    df = tracks.copy()
    df["u"] = (df.x1 + df.x2) / 2
    df["v"] = df.y2
    w = to_world(H, df[["u", "v"]].values)
    df["X"], df["Y"] = w[:, 0], w[:, 1]
    return df


def compute_speeds(df: pd.DataFrame, fps: float, scfg: dict, method: str | None = None,
                   window: int | None = None, scale: float = 1.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Araç başına hız tablosu ve her kare için anlık hız.

    scale: hızları çarpan (deneylerde şerit başına ölçek için); normalde 1.
    """
    method = method or scfg["method"]
    window = window or scfg["window_frames"]
    y0, y1 = scfg["roi_y_px"]
    # Ölçüm, araç ROI'ye girdikten sonraki ilk roi_max_s saniye ile sınırlanır (döngü dedektörü de hızı
    # aracın üzerinden geçtiği kısa anda ölçer; ışıkta bekleyen aracın uzun duruşu ölçüme karışmaz).
    max_frames = scfg.get("roi_max_s")
    max_frames = None if max_frames is None else max_frames * fps
    veh_rows, inst_rows = [], []
    for tid, g in df.groupby("id"):
        g = g.sort_values("kare")
        roi = (g.v >= y0) & (g.v <= y1)
        if max_frames is not None and roi.any():
            first = g.kare[roi].iloc[0]
            roi &= g.kare <= first + max_frames
        vs, inst = vehicle_speed(g.kare.values, g[["X", "Y"]].values, roi.values, fps, method, window,
                                 scfg["kalman_q"], scfg["kalman_r"], scfg["min_samples"], int(tid))
        spd = vs.speed_kmh * scale
        veh_rows.append(dict(id=int(tid), sinif=g.sinif.mode()[0], ilk_kare=int(g.kare.min()),
                             son_kare=int(g.kare.max()), hiz_kmh=round(spd, 2) if vs.valid else np.nan,
                             ornek_sayisi=vs.n_samples, gecerli=vs.valid,
                             ihlal=bool(vs.valid and spd > scfg["limit_kmh"])))
        inst_rows.append(pd.DataFrame(dict(kare=g.kare.values, id=int(tid), anlik_kmh=inst * scale,
                                           roi=roi.values)))
    veh = pd.DataFrame(veh_rows)
    inst = pd.concat(inst_rows, ignore_index=True) if inst_rows else pd.DataFrame()
    return veh, inst


def evaluate_against_gt(gt: list[GTVehicle], df: pd.DataFrame, veh: pd.DataFrame
                        ) -> tuple[pd.DataFrame, dict]:
    """Hızı ölçülmüş her gerçek araç için eşleşen izi ve hatayı bulur."""
    match = match_gt_to_tracks(gt, df)
    spd = veh.set_index("id")["hiz_kmh"]
    rows = []
    for gi, v in enumerate(gt):
        if v.speed_kmh is None:
            continue
        tid = match.get(gi)
        est = float(spd.get(tid, np.nan)) if tid is not None else np.nan
        rows.append(dict(gt_indeks=gi, iframe=v.iframe, serit=v.lane, motosiklet=v.moto, gercek_kmh=v.speed_kmh,
                         iz_id=tid if tid is not None else -1, tahmin_kmh=est, hata_kmh=est - v.speed_kmh))
    res = pd.DataFrame(rows)
    stats = error_stats(res.hata_kmh.values)
    stats["gt_arac"] = int(len(res))
    stats["eslesen"] = int((res.iz_id >= 0).sum())
    stats["hiz_olculen"] = int(res.tahmin_kmh.notna().sum())
    return res, stats


def build_detector_tracker(cfg: dict, fps: float):
    """Config'ten dedektör ve takipçi oluşturur (YOLO yüklemesi burada yapılır)."""
    from .detector import Detector
    from .tracker import Tracker

    d = cfg["detector"]
    det = Detector(d["weights"], imgsz=d["imgsz"], conf=d["conf"], iou=d["iou"], half=d.get("half", True),
                   road_polygon=d.get("road_polygon"), edge_margin=d.get("edge_margin"),
                   agnostic_nms=d.get("agnostic_nms", False))
    return det, Tracker(fps=fps, **cfg["tracker"])


def run_tracking(cfg: dict, start_frame: int = 0, max_frames: int | None = None, on_frame=None,
                 progress: bool = True) -> tuple[pd.DataFrame, float, int]:
    """Videoda tespit + takip. Döndürür: (izler tablosu, geçen süre [s], kare sayısı).

    on_frame(kare_no, görüntü, izler) verilirse her karede çağrılır (ör. takip videosu yazmak için).
    """
    import time

    from tqdm import tqdm

    from .detector import VEHICLE_CLASSES
    from .video_io import VideoReader

    v = cfg["video"]
    reader = VideoReader(v["path"], fps=v.get("fps"), start_frame=start_frame, max_frames=max_frames)
    det, trk = build_detector_tracker(cfg, reader.info.fps)
    rows, n = [], 0
    total = max_frames or (reader.info.frame_count - start_frame if reader.info.frame_count else None)
    t0 = time.perf_counter()
    for idx, t, frame in tqdm(reader, total=total, unit="kare", disable=not progress):
        tr = trk.update(det(frame), frame)
        for box, tid, conf, c in zip(tr.xyxy, tr.ids, tr.conf, tr.cls):
            rows.append(dict(kare=idx, t=round(t, 4), id=int(tid), sinif=VEHICLE_CLASSES.get(int(c), str(c)),
                             guven=round(float(conf), 3), x1=round(float(box[0]), 1), y1=round(float(box[1]), 1),
                             x2=round(float(box[2]), 1), y2=round(float(box[3]), 1)))
        if on_frame is not None:
            on_frame(idx, frame, tr)
        n += 1
    elapsed = time.perf_counter() - t0
    reader.close()
    return pd.DataFrame(rows), elapsed, n
