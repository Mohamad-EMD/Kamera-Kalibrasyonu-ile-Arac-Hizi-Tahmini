"""Modül 7 — Değerlendirme: yer gerçeğiyle eşleştirme ve hata ölçüleri (KG-1).

Eşleştirme (UTFPR): Her gerçek araç için plakanın ilk görüldüğü karede (iframe) plaka merkezi bilinir.
O karede plaka merkezini içeren takip kutusu aranır; birden fazla varsa plakaya en yakın alt kenarlı
(en küçük) kutu seçilir. Böylece hız tahmini doğru araçla karşılaştırılır.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .utfpr import GTVehicle


def match_gt_to_tracks(gt: list[GTVehicle], tracks: pd.DataFrame, frame_tol: int = 2,
                       forward_frames: int = 15) -> dict[int, int]:
    """{gt_indeksi: track_id}. tracks: kare, id, x1, y1, x2, y2 sütunları."""
    by_frame = {k: g for k, g in tracks.groupby("kare")}
    out = {}
    for gi, v in enumerate(gt):
        cx, cy = v.plate_center
        best = None
        for df in range(0, frame_tol + 1):
            for f in {v.iframe + df, v.iframe - df}:
                g = by_frame.get(f)
                if g is None:
                    continue
                inside = g[(g.x1 <= cx) & (cx <= g.x2) & (g.y1 <= cy) & (cy <= g.y2)]
                if len(inside):
                    area = (inside.x2 - inside.x1) * (inside.y2 - inside.y1)
                    best = int(inside.loc[area.idxmin(), "id"])
                    break
            if best is not None:
                break
        if best is None:
            # Araç o karede kadraja yeni giriyorsa (alt kenar filtresi kutuyu atmışsa), sonraki karelerde
            # plakanın x konumunu içeren ve alt kenarı plakanın altında kalan ilk kutu aranır.
            for f in range(v.iframe + frame_tol + 1, v.iframe + forward_frames + 1):
                g = by_frame.get(f)
                if g is None:
                    continue
                cand = g[(g.x1 <= cx) & (cx <= g.x2) & (g.y2 >= cy - 50)]
                if len(cand):
                    best = int(cand.loc[cand.y2.idxmax(), "id"])
                    break
        if best is not None:
            out[gi] = best
    return out


def error_stats(err: np.ndarray) -> dict:
    """err = tahmin - gerçek (km/sa)."""
    err = np.asarray(err, float)
    err = err[~np.isnan(err)]
    if len(err) == 0:
        return dict(n=0)
    a = np.abs(err)
    return dict(
        n=int(len(err)),
        MAE=float(a.mean()),
        RMSE=float(np.sqrt((err ** 2).mean())),
        ortalama_hata=float(err.mean()),       # + ise sistem hızlı ölçüyor
        medyan_mutlak=float(np.median(a)),
        p95_mutlak=float(np.percentile(a, 95)),
        maks_mutlak=float(a.max()),
        oran_3kmh=float((a <= 3).mean()),
        oran_5kmh=float((a <= 5).mean()),
    )
