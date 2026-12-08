"""Deneyler ve sonuç tabloları/grafikleri (KG-1, FG-5).

Ayar seti: Set01 (kalibrasyon ölçeği ve hız parametreleri burada seçildi). Test: diğer setler.
Önce her set için izler.csv üretilmiş olmalı (scripts/track_video.py).

  Tablo A: her set için ana sonuç (varsayılan ayarlarla)
  D1     : hız yöntemi (ham / pencere / kalman / kalman_pencere)
  D2     : pencere uzunluğu N (kalman_pencere)
  D3     : ROI ölçüm süresi sınırı
  D4     : tek ölçek / şerit başına ölçek
  Ayrıca : şeride ve hız aralığına göre hata; grafikler (tahmin–gerçek, hata dağılımı)

Örnek:
    python scripts/experiments.py --config configs/utfpr.yaml --sets Set01 Set02 Set03 Set04 Set05
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hiztahmini.calibration import Calibration  # noqa: E402
from hiztahmini.config import load_config, repo_path  # noqa: E402
from hiztahmini.evaluate import error_stats  # noqa: E402
from hiztahmini.pipeline import add_world_coords, compute_speeds, evaluate_against_gt  # noqa: E402
from hiztahmini.utfpr import load_gt  # noqa: E402

# Grafik renkleri (tek seri: mavi; yüzey ve yazı tonları)
BLUE, ORANGE, SURF, INK, INK2, GRID = "#2a78d6", "#eb6834", "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def stats_row(name, res):
    st = error_stats(res.hata_kmh.values)
    return dict(ad=name, gt_arac=len(res), olculen=st.get("n", 0), MAE=st.get("MAE"), RMSE=st.get("RMSE"),
                ort_hata=st.get("ortalama_hata"), medyan_mutlak=st.get("medyan_mutlak"),
                p95_mutlak=st.get("p95_mutlak"), oran_3=st.get("oran_3kmh"), oran_5=st.get("oran_5kmh"))


def style(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURF)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.tick_params(colors=INK2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sets", nargs="+", default=["Set01", "Set02", "Set03", "Set04", "Set05"])
    ap.add_argument("--tune-set", default="Set01")
    args = ap.parse_args()

    base = load_config(args.config)
    cal = Calibration.load(repo_path(base["calibration"]["file"]))
    lane_k = {int(k): v for k, v in cal.info.get("serit_basina_olcek", {}).items()}
    out = ROOT / base["output"]["dir"] / "deneyler"
    out.mkdir(parents=True, exist_ok=True)

    data = {}
    for s in args.sets:
        cfg = load_config(args.config, s)
        trk = ROOT / cfg["output"]["dir"] / Path(cfg["video"]["path"]).stem / "izler.csv"
        if not trk.exists():
            print("atlandı (izler.csv yok):", s)
            continue
        gt, _ = load_gt(cfg["video"]["gt_xml"])
        data[s] = (cfg, gt, add_world_coords(pd.read_csv(trk), cal.H))
    test_sets = [s for s in data if s != args.tune_set]
    fps, scfg = base["video"]["fps"], base["speed"]

    def evaluate(sets, **kw):
        parts = []
        for s in sets:
            cfg, gt, df = data[s]
            veh, _ = compute_speeds(df, fps, scfg, **kw)
            res, _ = evaluate_against_gt(gt, df, veh)
            res["set"] = s
            parts.append(res)
        return pd.concat(parts, ignore_index=True)

    # Tablo A: ana sonuç
    main_res = evaluate(list(data))
    main_res.to_csv(out / "tum_araclar.csv", index=False)
    rows = [stats_row(s + (" (ayar)" if s == args.tune_set else ""), main_res[main_res.set == s]) for s in data]
    if test_sets:
        rows.append(stats_row("TEST TOPLAM (" + ", ".join(test_sets) + ")", main_res[main_res.set.isin(test_sets)]))
    tA = pd.DataFrame(rows)
    tA.to_csv(out / "A_ana_sonuc.csv", index=False)
    print("\n=== A. Ana sonuç ===\n" + tA.round(2).to_string(index=False))
    test = main_res[main_res.set.isin(test_sets)] if test_sets else main_res

    # D1: yöntem
    d1 = []
    for m, n in [("ham", 1), ("pencere", scfg["window_frames"]), ("kalman", 1),
                 ("kalman_pencere", scfg["window_frames"])]:
        r = evaluate(test_sets or list(data), method=m, window=n)
        d1.append(stats_row(f"{m} (N={n})", r))
    d1 = pd.DataFrame(d1)
    d1.to_csv(out / "D1_yontem.csv", index=False)
    print("\n=== D1. Hız yöntemi (test setleri) ===\n" + d1.round(2).to_string(index=False))

    # D2: pencere uzunluğu
    d2 = []
    for n in [3, 5, 10, 15, 25]:
        r = evaluate(test_sets or list(data), method="kalman_pencere", window=n)
        d2.append(stats_row(f"N={n} ({n / fps:.2f} s)", r))
    d2 = pd.DataFrame(d2)
    d2.to_csv(out / "D2_pencere.csv", index=False)
    print("\n=== D2. Pencere uzunluğu (test setleri) ===\n" + d2.round(2).to_string(index=False))

    # D3: ROI ölçüm süresi sınırı
    d3 = []
    for T in [None, 1.0, 2.0, 3.0]:
        sc = dict(scfg, roi_max_s=T)
        parts = []
        for s in test_sets or list(data):
            cfg, gt, df = data[s]
            veh, _ = compute_speeds(df, fps, sc)
            parts.append(evaluate_against_gt(gt, df, veh)[0])
        d3.append(stats_row("sınır yok (tüm ROI)" if T is None else f"ilk {T:g} s", pd.concat(parts)))
    d3 = pd.DataFrame(d3)
    d3.to_csv(out / "D3_roi_suresi.csv", index=False)
    print("\n=== D3. ROI ölçüm süresi (test setleri) ===\n" + d3.round(2).to_string(index=False))

    # D4: tek ölçek / şerit başına ölçek  (şerit ölçekleri de sadece Set01'den)
    lane_res = test.copy()
    # lane_k: kalibrasyon sonrası Set01'de her şerit için gerçek/tahmin oranı (≈1 civarı göreli düzeltme)
    lane_res["tahmin_kmh"] = [t * lane_k.get(int(l), 1.0) for t, l in zip(lane_res.tahmin_kmh, lane_res.serit)]
    lane_res["hata_kmh"] = lane_res.tahmin_kmh - lane_res.gercek_kmh
    d4 = pd.DataFrame([stats_row("tek ölçek (tüm şeritler)", test), stats_row("şerit başına ölçek", lane_res)])
    d4.to_csv(out / "D4_olcek.csv", index=False)
    print(f"\n=== D4. Ölçek (şerit ölçekleri {lane_k}) ===\n" + d4.round(2).to_string(index=False))

    # Şeride / hıza göre
    by_lane = pd.DataFrame([stats_row(f"şerit {ln}", g) for ln, g in test.groupby("serit")])
    bins = pd.cut(test.gercek_kmh, [0, 30, 40, 50, 60, 200], labels=["<30", "30–40", "40–50", "50–60", ">60"])
    by_speed = pd.DataFrame([stats_row(str(b), g) for b, g in test.groupby(bins, observed=True)])
    by_lane.to_csv(out / "serit.csv", index=False)
    by_speed.to_csv(out / "hiz_araligi.csv", index=False)
    print("\n=== Şeride göre ===\n" + by_lane.round(2).to_string(index=False))
    print("\n=== Gerçek hız aralığına göre ===\n" + by_speed.round(2).to_string(index=False))

    # En büyük hatalar (hata analizi için)
    worst = test.reindex(test.hata_kmh.abs().sort_values(ascending=False).index).head(10)
    worst.to_csv(out / "en_buyuk_hatalar.csv", index=False)
    print("\n=== En büyük 10 hata ===\n" + worst.round(2).to_string(index=False))

    # Grafikler (test setleri)
    t = test.dropna(subset=["tahmin_kmh"])
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=160)
    fig.patch.set_facecolor(SURF)
    lim = (0, max(75, float(t[["gercek_kmh", "tahmin_kmh"]].max().max()) + 5))
    ax.plot(lim, lim, color=INK2, linewidth=1, linestyle="--", label="tahmin = gerçek")
    ax.fill_between(lim, [lim[0] - 5, lim[1] - 5], [lim[0] + 5, lim[1] + 5], color=BLUE, alpha=0.08,
                    linewidth=0, label="±5 km/sa")
    ax.scatter(t.gercek_kmh, t.tahmin_kmh, s=14, color=BLUE, alpha=0.75, edgecolors=SURF, linewidths=0.5,
               label=f"araç (n = {len(t)})")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    style(ax, "Tahmin edilen ve gerçek hız (test setleri)", "Gerçek hız — endüktif döngü (km/sa)",
          "Tahmin edilen hız (km/sa)")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "grafik_tahmin_gercek.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=160)
    fig.patch.set_facecolor(SURF)
    e = t.hata_kmh.clip(-15, 15)
    ax.hist(e, bins=np.arange(-15, 15.5, 1), color=BLUE, edgecolor=SURF, linewidth=1)
    ax.axvline(0, color=INK2, linewidth=1)
    style(ax, "Hız hatası dağılımı (test setleri)", "Hata = tahmin − gerçek (km/sa; ±15'te kırpıldı)",
          "Araç sayısı")
    fig.tight_layout()
    fig.savefig(out / "grafik_hata_dagilimi.png")
    plt.close(fig)

    summary = dict(ana=tA.to_dict("records"), D1=d1.to_dict("records"), D2=d2.to_dict("records"),
                   D3=d3.to_dict("records"),
                   D4=d4.to_dict("records"), serit=by_lane.to_dict("records"), hiz=by_speed.to_dict("records"))
    (out / "deneyler.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float),
                                       encoding="utf-8")
    print("\nKaydedildi:", out)


if __name__ == "__main__":
    main()
