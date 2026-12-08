"""Modül 4 — Kamera kalibrasyonu: homografi ile piksel -> metre (FG-2, FG-5).

Yol düzlemini düz kabul ederiz. Görüntüdeki bir nokta (u, v) ile yol üzerindeki konumu (X, Y) [metre]
arasındaki ilişki 3x3'lük homografi matrisi H ile verilir:  [X, Y, 1]^T ~ H [u, v, 1]^T.
H, görüntüde köşeleri bilinen ve gerçek ölçüleri bilinen bir dikdörtgenden (4 nokta) hesaplanır.

Bu modülde iki yol vardır:
  * Genel yol: 4 (veya daha fazla) görüntü noktası + gerçek koordinatları -> H  (homography_from_points)
  * Şerit çizgisi yolu: iki şerit çizgisi + durma çizgisine paralel iki satır bir dikdörtgen oluşturur
    (rectangle_from_lane_lines). Genişliği şerit genişliği, uzunluğu kalibrasyonla bulunur.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml


# ---------------------------------------------------------------- temel dönüşümler
def homography_from_points(img_pts, world_pts) -> np.ndarray:
    """Görüntü noktaları (N,2 piksel) ve yol koordinatları (N,2 metre) -> H (3x3). N >= 4."""
    img_pts = np.asarray(img_pts, np.float64)
    world_pts = np.asarray(world_pts, np.float64)
    if len(img_pts) == 4:
        return cv2.getPerspectiveTransform(img_pts.astype(np.float32), world_pts.astype(np.float32))
    H, _ = cv2.findHomography(img_pts, world_pts, 0)  # en küçük kareler
    return H


def to_world(H: np.ndarray, pts) -> np.ndarray:
    """Piksel noktaları (N,2) -> yol düzleminde metre (N,2)."""
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    if len(pts) == 0:
        return np.zeros((0, 2))
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def to_image(H: np.ndarray, pts) -> np.ndarray:
    """Yol düzlemindeki noktalar (metre) -> piksel."""
    return to_world(np.linalg.inv(H), pts)


# ---------------------------------------------------------------- şerit çizgileri
def white_mask(img: np.ndarray, min_gray: int = 170, max_sat: int = 60) -> np.ndarray:
    """Yol çizgisi gibi parlak ve renksiz pikseller."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    s = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]
    return ((g > min_gray) & (s < max_sat)).astype(np.uint8)


def fit_lane_line(mask: np.ndarray, guess: tuple[tuple[float, float], tuple[float, float]],
                  y_range: tuple[int, int], search_px: int = 60) -> tuple[float, float, float]:
    """Yaklaşık iki noktası verilen (x,y) çizginin çevresindeki beyaz piksellerden x = a*y + b uydurur.

    Döndürür: (a, b, artık standart sapması [px]).
    """
    (x1, y1), (x2, y2) = guess
    pts = []
    for y in range(int(y_range[0]), int(y_range[1]), 3):
        xe = x1 + (x2 - x1) * (y - y1) / (y2 - y1)
        lo, hi = int(max(0, xe - search_px)), int(min(mask.shape[1] - 1, xe + search_px))
        xs = np.where(mask[y, lo:hi])[0]
        if len(xs) > 3:
            pts.append((y, lo + xs.mean()))
    pts = np.asarray(pts)
    if len(pts) < 10:
        raise ValueError(f"Şerit çizgisi bulunamadı (nokta sayısı {len(pts)}). Tahmini noktaları kontrol edin.")
    a, b = np.polyfit(pts[:, 0], pts[:, 1], 1)
    res = pts[:, 1] - (a * pts[:, 0] + b)
    return float(a), float(b), float(res.std())


def fit_stop_line_slope(mask: np.ndarray, y_guess: tuple[float, float], x_range: tuple[int, int],
                        search_px: int = 30) -> float:
    """Durma çizgisinin (yola dik) görüntüdeki eğimi dy/dx. y_guess: (sol ucu y, sağ ucu y)."""
    pts = []
    for x in range(int(x_range[0]), int(x_range[1]), 5):
        ye = y_guess[0] + (y_guess[1] - y_guess[0]) * (x - x_range[0]) / (x_range[1] - x_range[0])
        lo, hi = int(max(0, ye - search_px)), int(min(mask.shape[0] - 1, ye + search_px))
        ys = np.where(mask[lo:hi, x])[0]
        if len(ys) > 3:
            pts.append((x, lo + ys.mean()))
    pts = np.asarray(pts)
    a, _ = np.polyfit(pts[:, 0], pts[:, 1], 1)
    return float(a)


def rectangle_from_lane_lines(left: tuple[float, float], right: tuple[float, float], stop_slope: float,
                              y_far: float, y_near: float, x_ref: float = 960.0) -> np.ndarray:
    """İki şerit çizgisi (x = a*y + b) ile durma çizgisine paralel iki satırın kesişimi: 4 köşe.

    Satır denklemi: y = y0 + stop_slope * (x - x_ref). Sıra: uzak-sol, uzak-sağ, yakın-sağ, yakın-sol.
    """
    def cross(line, y0):
        a, b = line
        # x = a*y + b  ve  y = y0 + s*(x - x_ref)  ->  x = a*(y0 + s*x - s*x_ref) + b
        x = (a * (y0 - stop_slope * x_ref) + b) / (1 - a * stop_slope)
        return x, y0 + stop_slope * (x - x_ref)

    return np.array([cross(left, y_far), cross(right, y_far), cross(right, y_near), cross(left, y_near)])


def rectangle_world(width_m: float, length_m: float) -> np.ndarray:
    """Dikdörtgenin yol koordinatları. X: yola dik (sağa +), Y: yol boyunca (kameradan uzağa +).
    Yakın kenar Y=0, uzak kenar Y=length."""
    return np.array([[0, length_m], [width_m, length_m], [width_m, 0], [0, 0]], np.float64)


# ---------------------------------------------------------------- arka plan ve kuş bakışı
def median_background(frames: list[np.ndarray]) -> np.ndarray:
    """Araçsız (ya da az araçlı) karelerden piksel bazında medyan -> temiz yol görüntüsü."""
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def birds_eye(img: np.ndarray, H: np.ndarray, x_range=(-4.0, 8.0), y_range=(-2.0, 30.0),
              px_per_m: float = 25.0) -> np.ndarray:
    """Görüntüyü yukarıdan bakışa çevirir. Çıktıda yukarı = yol boyunca uzak."""
    w = int((x_range[1] - x_range[0]) * px_per_m)
    h = int((y_range[1] - y_range[0]) * px_per_m)
    # metre -> çıktı pikseli: u = (X - x0)*s,  v = (y1 - Y)*s
    M = np.array([[px_per_m, 0, -x_range[0] * px_per_m],
                  [0, -px_per_m, y_range[1] * px_per_m],
                  [0, 0, 1]])
    return cv2.warpPerspective(img, M @ H, (w, h))


# ---------------------------------------------------------------- kayıt
@dataclass
class Calibration:
    H: np.ndarray
    image_points: np.ndarray
    world_points: np.ndarray
    info: dict = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        data = dict(H=self.H.tolist(), image_points=self.image_points.tolist(),
                    world_points=self.world_points.tolist(), info=self.info)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

    @staticmethod
    def load(path: str | Path) -> "Calibration":
        with open(path, encoding="utf-8") as f:
            d = yaml.safe_load(f)
        return Calibration(np.array(d["H"]), np.array(d["image_points"]),
                           np.array(d["world_points"]), d.get("info", {}))
