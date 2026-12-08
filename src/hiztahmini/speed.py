"""Modül 5 — Hız kestirimi (FG-5).

Girdi: her araç için (kare, X, Y) dizisi [metre, yol düzleminde].
Adımlar (Hafta 7 tasarımı):
  1. Kalman filtresi (sabit hız modeli, durum [X, Y, Vx, Vy]) ile titreyen konumu yumuşatma
  2. Pencereli hız: v = |P(t) - P(t-N)| / (N / FPS) * 3.6   [km/sa]
  3. Araç başına tek hız: ölçüm bölgesindeki (ROI) pencere hızlarının medyanı

Karşılaştırma için dört yöntem vardır:
  "ham"            : Kalman yok, ardışık iki kare (N = 1)
  "pencere"        : Kalman yok, N karelik pencere
  "kalman"         : Kalman filtresinin hız durumu |(Vx, Vy)|
  "kalman_pencere" : Kalman ile yumuşatılmış konum + N karelik pencere  (varsayılan)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

METHODS = ("ham", "pencere", "kalman", "kalman_pencere")


def kalman_cv(frames: np.ndarray, xy: np.ndarray, fps: float, q: float = 2.0, r: float = 0.15
              ) -> tuple[np.ndarray, np.ndarray]:
    """Sabit hız modelli Kalman filtresi.

    q: süreç gürültüsü (ivme spektral yoğunluğu, m^2/s^3) — büyükse filtre hızlı değişime izin verir.
    r: ölçüm gürültüsü standart sapması (m) — konumun ne kadar titrediği.
    Kare atlamaları (araç bir kaç kare görünmezse) dt ile doğru şekilde ele alınır.
    Döndürür: yumuşatılmış konum (N,2), hız vektörü (N,2) [m/s].
    """
    n = len(frames)
    out_xy = np.zeros((n, 2))
    out_v = np.zeros((n, 2))
    if n == 0:
        return out_xy, out_v
    x = np.array([xy[0, 0], xy[0, 1], 0.0, 0.0])
    P = np.diag([r ** 2, r ** 2, 100.0, 100.0])  # başlangıç hızı bilinmiyor
    Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
    R = np.eye(2) * r ** 2
    out_xy[0] = x[:2]
    for i in range(1, n):
        dt = (frames[i] - frames[i - 1]) / fps
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        q3, q2, q1 = q * dt ** 3 / 3, q * dt ** 2 / 2, q * dt
        Q = np.array([[q3, 0, q2, 0], [0, q3, 0, q2], [q2, 0, q1, 0], [0, q2, 0, q1]])
        x = F @ x
        P = F @ P @ F.T + Q
        y = xy[i] - Hm @ x
        S = Hm @ P @ Hm.T + R
        K = P @ Hm.T @ np.linalg.inv(S)
        x = x + K @ y
        P = (np.eye(4) - K @ Hm) @ P
        out_xy[i], out_v[i] = x[:2], x[2:]
    out_v[0] = out_v[1] if n > 1 else 0
    return out_xy, out_v


def window_speed(frames: np.ndarray, xy: np.ndarray, fps: float, n: int) -> np.ndarray:
    """Her an için N kare önceki konuma göre hız [km/sa]. Yeterli geçmiş yoksa NaN.

    Kare atlaması varsa, N ile 1,5N arasındaki en yakın geçmiş kare kullanılır.
    """
    v = np.full(len(frames), np.nan)
    j = 0
    for i in range(len(frames)):
        target = frames[i] - n
        while j + 1 < i and frames[j + 1] <= target:
            j += 1
        if j < i and frames[j] <= target and frames[i] - frames[j] <= 1.5 * n:
            dt = (frames[i] - frames[j]) / fps
            v[i] = np.linalg.norm(xy[i] - xy[j]) / dt * 3.6
    return v


def instant_speeds(frames: np.ndarray, xy: np.ndarray, fps: float, method: str = "kalman_pencere",
                   window: int = 25, q: float = 2.0, r: float = 0.15) -> np.ndarray:
    """Bir aracın her karesi için anlık hız [km/sa] (seçilen yönteme göre)."""
    if method == "ham":
        return window_speed(frames, xy, fps, 1)
    if method == "pencere":
        return window_speed(frames, xy, fps, window)
    sm, vel = kalman_cv(frames, xy, fps, q, r)
    if method == "kalman":
        out = np.linalg.norm(vel, axis=1) * 3.6
        out[: min(5, len(out))] = np.nan  # filtre yerleşene kadar
        return out
    if method == "kalman_pencere":
        return window_speed(frames, sm, fps, window)
    raise ValueError(f"Bilinmeyen yöntem: {method}")


@dataclass
class VehicleSpeed:
    track_id: int
    speed_kmh: float          # ROI içindeki anlık hızların medyanı (geçersizse NaN)
    n_samples: int            # ROI içindeki geçerli örnek sayısı
    valid: bool


def vehicle_speed(frames, xy, roi_mask, fps, method="kalman_pencere", window=25, q=2.0, r=0.15,
                  min_samples=10, track_id=-1) -> tuple[VehicleSpeed, np.ndarray]:
    """Araç başına tek hız + her karedeki anlık hız dizisi."""
    frames = np.asarray(frames)
    xy = np.asarray(xy, float)
    inst = instant_speeds(frames, xy, fps, method, window, q, r)
    sel = np.asarray(roi_mask, bool) & ~np.isnan(inst)
    n = int(sel.sum())
    spd = float(np.median(inst[sel])) if n > 0 else float("nan")
    return VehicleSpeed(track_id, spd, n, n >= min_samples), inst
