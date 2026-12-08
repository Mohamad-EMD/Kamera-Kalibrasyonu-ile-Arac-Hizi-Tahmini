"""Modül 6 — Görselleştirme ve çıktı (FG-6, FG-7).

TrackDrawer: kutu, kimlik ve iz (takip görüntüsü).
SpeedDrawer: kutu, kimlik, km/sa; hız sınırını aşan araçlar kırmızı; ölçüm bölgesi (ROI) yarı saydam.
"""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from .detector import VEHICLE_CLASSES


def save_image(path: str | Path, img: np.ndarray, quality: int = 92) -> None:
    """cv2.imwrite Windows'ta Türkçe karakterli yollarda sessizce başarısız olur; bu yüzden
    görüntüyü bellekte kodlayıp dosyaya Python ile yazıyoruz."""
    ext = Path(path).suffix or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext.lower() in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise IOError(f"Görüntü kodlanamadı: {path}")
    Path(path).write_bytes(buf.tobytes())


def _color(track_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(int(track_id) * 7919)
    return tuple(int(c) for c in rng.integers(64, 255, 3))


class TrackDrawer:
    def __init__(self, trail_len: int = 30):
        self.trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=trail_len))

    def draw(self, frame: np.ndarray, xyxy: np.ndarray, ids: np.ndarray, cls: np.ndarray,
             labels: dict[int, str] | None = None) -> np.ndarray:
        img = frame.copy()
        scale = max(img.shape[1] / 1920, 0.5)
        for box, tid, c in zip(xyxy, ids, cls):
            x1, y1, x2, y2 = map(int, box)
            col = _color(tid)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, max(1, int(2 * scale)))
            self.trails[int(tid)].append(((x1 + x2) // 2, y2))
            pts = np.array(self.trails[int(tid)], np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], False, col, max(1, int(2 * scale)))
            text = (labels or {}).get(int(tid), f"ID {tid} {VEHICLE_CLASSES.get(int(c), '')}")
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, max(1, int(2 * scale)))
            cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 6, y1), col, -1)
            cv2.putText(img, text, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (0, 0, 0),
                        max(1, int(2 * scale)), cv2.LINE_AA)
        return img


class SpeedDrawer:
    """Hız çıktısı: her araçta 'ID 12 | 47 km/sa'. Sınırı aşan kırmızı, ölçülen araçlar yeşil,
    henüz ölçülmeyen (ROI'ye girmemiş) araçlar gri çizilir."""

    def __init__(self, limit_kmh: float, roi_y: tuple[int, int] | None = None, font_scale: float = 0.9):
        self.limit = limit_kmh
        self.roi_y = roi_y
        self.fs = font_scale

    def draw(self, frame: np.ndarray, boxes: list[tuple], header: str = "") -> np.ndarray:
        """boxes: (x1, y1, x2, y2, track_id, hiz_kmh | None, kesin_mi) listesi."""
        img = frame.copy()
        if self.roi_y is not None:
            over = img.copy()
            cv2.rectangle(over, (0, self.roi_y[0]), (img.shape[1], self.roi_y[1]), (255, 200, 0), -1)
            img = cv2.addWeighted(over, 0.12, img, 0.88, 0)
            for y in self.roi_y:
                cv2.line(img, (0, y), (img.shape[1], y), (255, 200, 0), 2)
        for x1, y1, x2, y2, tid, spd, final in boxes:
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            if spd is None or np.isnan(spd):
                col, text = (160, 160, 160), f"ID {tid}"
            else:
                col = (0, 0, 255) if spd > self.limit else (0, 200, 0)
                text = f"ID {tid} | {spd:.0f} km/sa" + ("" if final else "*")
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 3)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, self.fs, 2)
            ty = max(y1, th + 10)
            cv2.rectangle(img, (x1, ty - th - 10), (x1 + tw + 8, ty), col, -1)
            cv2.putText(img, text, (x1 + 4, ty - 6), cv2.FONT_HERSHEY_SIMPLEX, self.fs, (255, 255, 255), 2, cv2.LINE_AA)
        if header:
            (tw, th), _ = cv2.getTextSize(header, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
            cv2.rectangle(img, (10, 10), (24 + tw, 30 + th), (0, 0, 0), -1)
            cv2.putText(img, header, (17, 22 + th), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        return img
