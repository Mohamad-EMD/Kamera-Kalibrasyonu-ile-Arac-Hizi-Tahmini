"""Masaüstü arayüzü (PySide6): video seç → canlı çalıştır → sonuçlar → gerçek hızlarla karşılaştır.

Akış:
  * Her videoda kalibrasyon penceresi açılır: ilk karede 4 noktaya tıklanır ya da "Önerilen noktaları seç"
    butonuyla kayıtlı noktalar ve ölçüler doldurulur (ya da kalibrasyonsuz, sadece tespit + takip).
  * UTFPR videosu (yanında aynı adlı .xml varsa ya da adı SetXX ile başlıyorsa): önerilen noktalar Set01'den
    hesaplanan kalibrasyondur (configs/kalibrasyon_utfpr.yaml); 30,15 FPS ve sabit ölçüm bölgesi kullanılır;
    XML varsa sonunda gerçek hızlarla karşılaştırılır.
  * Başka bir video: önerilen noktalar videonun yanındaki <ad>_kalibrasyon.yaml'dan gelir (varsa).
    Gerçek hız olmadığı için karşılaştırma sekmesi boş kalır.

Canlı ekrandaki hızlar yaklaşık (ham konum, 5 karelik pencere) değerlerdir; video bitince resmi hesap
(Kalman + pencere + ROI medyanı, pipeline.compute_speeds) yapılır ve sonuç/karşılaştırma sekmeleri onu gösterir.
Böylece arayüzün sonuçları komut satırı (scripts/run_pipeline.py) ile birebir aynıdır.
"""

from __future__ import annotations

import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PySide6.QtCore import QObject, QPointF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QLayout,
                               QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QListWidget, QMainWindow,
                               QMessageBox, QProgressBar, QPushButton, QSizePolicy, QTableWidget, QTableWidgetItem,
                               QTabWidget, QVBoxLayout, QWidget)

from .calibration import Calibration, birds_eye, homography_from_points, rectangle_world, to_world
from .config import ROOT, load_config, repo_path
from .detector import VEHICLE_CLASSES
from .evaluate import error_stats
from .pipeline import add_world_coords, build_detector_tracker, compute_speeds, evaluate_against_gt
from .utfpr import load_gt
from .video_io import VideoReader
from .visualize import SpeedDrawer

CONFIG = ROOT / "configs" / "utfpr.yaml"
DEMO_DIR = ROOT.parent / "demo_videolar"

INK, PAPER, BLUE, RED, GREEN, MUTED = "#14213D", "#F7F6F2", "#2A78D6", "#D64545", "#0F7A3D", "#4A5568"

BEV_EMPTY = "Kalibrasyon yapılınca\nyolun kuş bakışı\ngörünüşü burada çıkar"

MODULES = [
    ("1", "Video okuma", "video_io.py"),
    ("2", "Araç tespiti", "detector.py · YOLO11s"),
    ("3", "Araç takibi", "tracker.py · ByteTrack"),
    ("4", "Kalibrasyon", "calibration.py · homografi"),
    ("5", "Hız kestirimi", "speed.py · pencere + medyan"),
    ("6", "Görselleştirme", "visualize.py"),
    ("7", "Değerlendirme", "evaluate.py · MAE / RMSE"),
]


def to_qimage(bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


# ======================================================================== kuş bakışı harita
class BirdsEyeMap:
    """Yolun yukarıdan görünüşü: homografi (H) ile düzeltilmiş kare + araçların yoldaki konumu (metre).

    Hız, bu görüntüden değil doğrudan araç noktalarının metre konumundan hesaplanır; harita aynı H'nin
    ne yaptığını gösterir. x_range / y_range metre cinsinden gösterilen alandır.
    """

    HEIGHT_PX = 460

    def __init__(self, cal: Calibration, roi: tuple[int, int], frame_width: int,
                 x_range: tuple[float, float] | None = None, y_range: tuple[float, float] | None = None):
        self.H, self.rect = cal.H, cal.world_points
        if x_range is None:  # genel durum: kalibrasyon dikdörtgeninin çevresi
            (xa, ya), (xb, yb) = self.rect.min(axis=0), self.rect.max(axis=0)
            y_range = (ya - 0.15 * (yb - ya), yb + 0.3 * (yb - ya))
            half = max(0.8 * (xb - xa), 0.4 * (y_range[1] - y_range[0]))
            x_range = ((xa + xb) / 2 - half, (xa + xb) / 2 + half)
        self.x_range, self.y_range = x_range, y_range
        self.ppm = self.HEIGHT_PX / (y_range[1] - y_range[0])
        # ölçüm bölgesinin üst ve alt sınırı (videodaki mavi çizgiler) haritada
        self.roi_lines = [to_world(self.H, [(0, y), (frame_width, y)]) for y in roi]

    def _px(self, xy) -> tuple[int, int]:
        lim = 20000  # çok uzak noktalar OpenCV'nin tamsayı sınırını aşmasın
        u = (xy[0] - self.x_range[0]) * self.ppm
        v = (self.y_range[1] - xy[1]) * self.ppm
        return int(np.clip(u, -lim, lim)), int(np.clip(v, -lim, lim))

    def draw(self, frame: np.ndarray, cars=()) -> np.ndarray:
        """cars: (id, metre konumları [eski..yeni], sınırı aştı mı) listesi."""
        img = birds_eye(frame, self.H, self.x_range, self.y_range, self.ppm)
        h, w = img.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        for line in self.roi_lines:
            cv2.line(img, self._px(line[0]), self._px(line[1]), (230, 180, 30), 1, cv2.LINE_AA)
        cv2.polylines(img, [np.array([self._px(q) for q in self.rect], np.int32)], True, (0, 215, 255), 2, cv2.LINE_AA)
        # metre cetveli (sol kenar)
        span = self.y_range[1] - self.y_range[0]
        step = next((k for k in (1, 2, 5, 10, 20, 50) if span / k <= 8), 100)
        for m in range(int(np.ceil(self.y_range[0] / step)) * step, int(self.y_range[1]) + 1, step):
            v = self._px((0, m))[1]
            if 12 < v < h - 4:
                cv2.line(img, (0, v), (8, v), (255, 255, 255), 2)
                for color, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                    cv2.putText(img, f"{m} m", (12, v + 5), font, 0.55, color, th, cv2.LINE_AA)
        for tid, path, viol in cars:
            color = (60, 60, 230) if viol else (0, 200, 0)
            pts = [self._px(q) for q in path]
            if len(pts) > 1:
                cv2.polylines(img, [np.array(pts, np.int32)], False, color, 2, cv2.LINE_AA)
            u, v = pts[-1]
            if 0 <= u < w and 0 <= v < h:
                cv2.circle(img, (u, v), 8, color, -1, cv2.LINE_AA)
                cv2.circle(img, (u, v), 8, (255, 255, 255), 2, cv2.LINE_AA)
                for c, th in (((0, 0, 0), 5), ((255, 255, 255), 2)):
                    cv2.putText(img, f"ID {tid}", (u + 12, v + 6), font, 0.65, c, th, cv2.LINE_AA)
        return img


# ======================================================================== canlı hız (yaklaşık)
class LiveTrack:
    """Bir aracın canlı (yaklaşık) hızı: ham konum + N karelik pencere, ROI'ye girişten sonraki ilk
    max_s saniyedeki pencere hızlarının medyanı. Resmi hesap video bitince yapılır."""

    def __init__(self):
        self.frames, self.xy = [], []
        self.roi_speeds: list[float] = []
        self.roi_first = None
        self.final = False
        self.reported = False

    def update(self, frame, xy, v_img, fps, n, roi, max_frames, min_samples):
        self.frames.append(frame)
        self.xy.append(xy)
        spd = None
        target = frame - n
        for j in range(len(self.frames) - 2, max(-1, len(self.frames) - 3 * n - 2), -1):
            if self.frames[j] <= target:
                if frame - self.frames[j] <= 1.5 * n:
                    dt = (frame - self.frames[j]) / fps
                    spd = float(np.linalg.norm(np.subtract(xy, self.xy[j])) / dt * 3.6)
                break
        in_roi = roi[0] <= v_img <= roi[1]
        if self.final:
            return
        if in_roi:
            if self.roi_first is None:
                self.roi_first = frame
            if frame - self.roi_first <= max_frames and spd is not None:
                self.roi_speeds.append(spd)
        if self.roi_first is not None and len(self.roi_speeds) >= min_samples and (
                not in_roi or frame - self.roi_first > max_frames):
            self.final = True

    @property
    def speed(self):
        return float(np.median(self.roi_speeds)) if self.roi_speeds else None


# ======================================================================== işçi iş parçacığı
class Worker(QObject):
    frame_ready = Signal(QImage, object, dict)  # video karesi, kuş bakışı (QImage | None), istatistik
    vehicle_done = Signal(int, str, float, bool)
    finished = Signal(dict)
    failed = Signal(str)

    def __init__(self, video: str, cfg: dict, H: np.ndarray | None, gt_xml: str | None, fps: float,
                 roi: tuple[int, int], bev: BirdsEyeMap | None = None, display_width: int = 1280):
        super().__init__()
        self.video, self.cfg, self.H, self.gt_xml, self.fps = video, cfg, H, gt_xml, fps
        self.roi, self.bev, self.display_width = roi, bev, display_width
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            self._run()
        except Exception as e:  # arayüzde gösterilsin
            import traceback
            self.failed.emit(f"{e}\n\n{traceback.format_exc()}")

    def _run(self):
        s = self.cfg["speed"]
        n, min_s = s["window_frames"], s["min_samples"]
        max_frames = (s.get("roi_max_s") or 1e9) * self.fps
        reader = VideoReader(self.video, fps=self.fps)
        total = reader.info.frame_count
        det, trk = build_detector_tracker(self.cfg, self.fps)
        # çizim, ekranda gösterilecek küçültülmüş görüntü üzerinde yapılır (daha hızlı)
        scale = self.display_width / reader.info.width
        roi_disp = (int(self.roi[0] * scale), int(self.roi[1] * scale))
        drawer = SpeedDrawer(s["limit_kmh"], roi_disp if self.H is not None else None, font_scale=0.7)
        live: dict[int, LiveTrack] = {}
        rows, ids_seen, violations = [], set(), 0
        times = {k: deque(maxlen=30) for k in ("okuma", "tespit", "takip", "kalibrasyon", "hiz", "cizim")}
        fps_hist = deque(maxlen=30)
        trail = max(2, round(self.fps))  # haritada son ~1 saniyenin izi
        t_start = time.perf_counter()
        it = iter(reader)
        idx = 0
        while not self._stop:
            t0 = time.perf_counter()
            try:
                idx, t, frame = next(it)
            except StopIteration:
                break
            t1 = time.perf_counter()
            d = det(frame)
            t2 = time.perf_counter()
            tr = trk.update(d, frame)
            t3 = time.perf_counter()
            for box, tid, conf, c in zip(tr.xyxy, tr.ids, tr.conf, tr.cls):
                rows.append((idx, round(t, 4), int(tid), VEHICLE_CLASSES.get(int(c), str(c)), round(float(conf), 3),
                             *[round(float(x), 1) for x in box]))
                ids_seen.add(int(tid))
            # kalibrasyon: alt-orta nokta -> metre
            world = None
            if self.H is not None and len(tr):
                bc = np.stack([(tr.xyxy[:, 0] + tr.xyxy[:, 2]) / 2, tr.xyxy[:, 3]], axis=1)
                world = to_world(self.H, bc)
            t4 = time.perf_counter()
            # canlı hız
            boxes, cars, example = [], [], None
            for k, (box, tid) in enumerate(zip(tr.xyxy, tr.ids)):
                tid = int(tid)
                spd, fin = None, False
                if world is not None:
                    lt = live.setdefault(tid, LiveTrack())
                    lt.update(idx, world[k], float(box[3]), self.fps, n, self.roi, max_frames, min_s)
                    spd, fin = lt.speed, lt.final
                    cars.append((tid, lt.xy[-trail:], spd is not None and spd > s["limit_kmh"]))
                    if fin and not lt.reported:
                        lt.reported = True
                        viol = spd is not None and spd > s["limit_kmh"]
                        violations += int(viol)
                        self.vehicle_done.emit(tid, VEHICLE_CLASSES.get(int(tr.cls[k]), ""), spd or 0.0, viol)
                    if example is None:
                        example = (tid, world[k])
                boxes.append((*(box * scale), tid, np.nan if spd is None else spd, fin))
            t5 = time.perf_counter()
            # çizim
            small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            disp = drawer.draw(small, boxes, f"t = {t:5.1f} s   kare {idx + 1}/{total or '?'}")
            # harita iki karede bir çizilir: göze akıcı gelir, işleme hızını az etkiler
            bev = to_qimage(self.bev.draw(frame, cars)) if self.bev is not None and idx % 2 == 0 else None
            t6 = time.perf_counter()
            for k, (a, b) in zip(times, ((t0, t1), (t1, t2), (t2, t3), (t3, t4), (t4, t5), (t5, t6))):
                times[k].append((b - a) * 1000)
            fps_hist.append(t6 - t0)
            stats = dict(kare=idx + 1, toplam=total, t=t, fps=len(fps_hist) / max(sum(fps_hist), 1e-6),
                         tespit=len(d), aktif=len(tr), toplam_id=len(ids_seen),
                         olculen=sum(1 for v in live.values() if v.final), ihlal=violations,
                         ornek=example, ms={k: float(np.mean(v)) for k, v in times.items()})
            self.frame_ready.emit(to_qimage(disp), bev, stats)
        reader.close()
        elapsed = time.perf_counter() - t_start
        self.finished.emit(self._finish(rows, idx + 1, elapsed))

    def _finish(self, rows, n_frames, elapsed) -> dict:
        cols = ["kare", "t", "id", "sinif", "guven", "x1", "y1", "x2", "y2"]
        tracks = pd.DataFrame(rows, columns=cols)
        out = ROOT / self.cfg["output"]["dir"] / Path(self.video).stem
        out.mkdir(parents=True, exist_ok=True)
        tracks.to_csv(out / "izler.csv", index=False)
        result = dict(kare=n_frames, sure=elapsed, fps=n_frames / max(elapsed, 1e-6), cikti=str(out),
                      tracks=tracks, veh=None, res=None, stats=None, durduruldu=self._stop)
        if self.H is None or tracks.empty:
            return result
        df = add_world_coords(tracks, self.H)
        scfg = dict(self.cfg["speed"], roi_y_px=list(self.roi))
        veh, inst = compute_speeds(df, self.fps, scfg)
        veh.to_csv(out / "araclar.csv", index=False)
        result["veh"] = veh
        summary = dict(video=Path(self.video).name, iz=int(len(veh)), hizi_olculen=int(veh.gecerli.sum()),
                       ihlal=int(veh.ihlal.sum()), fps=round(result["fps"], 1))
        if self.gt_xml and not self._stop:
            gt, _ = load_gt(self.gt_xml)
            res, st = evaluate_against_gt(gt, df, veh)
            res.to_csv(out / "degerlendirme.csv", index=False)
            result["res"], result["stats"] = res, st
            summary.update(st)
        (out / "ozet.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return result


# ======================================================================== kalibrasyon penceresi
class ClickImage(QLabel):
    """İlk kareyi gösterir; tıklanan 4 noktayı sırayla işaretler."""
    NAMES = ["1 uzak-sol", "2 uzak-sağ", "3 yakın-sağ", "4 yakın-sol"]

    def __init__(self, frame: np.ndarray, max_w=1100, max_h=620):
        super().__init__()
        self.frame = frame
        self.scale = min(1.0, max_w / frame.shape[1], max_h / frame.shape[0])
        self.base = QPixmap.fromImage(to_qimage(cv2.resize(frame, None, fx=self.scale, fy=self.scale)))
        self.points: list[tuple[float, float]] = []
        self.setFixedSize(self.base.size())
        self._redraw()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and len(self.points) < 4:
            p = e.position()
            self.points.append((p.x() / self.scale, p.y() / self.scale))
        elif e.button() == Qt.RightButton and self.points:
            self.points.pop()
        self._redraw()

    def _redraw(self):
        pm = self.base.copy()
        qp = QPainter(pm)
        qp.setRenderHint(QPainter.Antialiasing)
        pts = [QPointF(x * self.scale, y * self.scale) for x, y in self.points]
        if len(pts) == 4:
            qp.setPen(QPen(QColor(0, 220, 0), 3))
            qp.drawPolygon(pts)
        for i, p in enumerate(pts):
            qp.setPen(QPen(QColor(255, 255, 255), 2))
            qp.setBrush(QBrush(QColor(RED)))
            qp.drawEllipse(p, 7, 7)
            qp.setFont(QFont("Segoe UI", 11, QFont.Bold))
            qp.drawText(p + QPointF(10, -10), self.NAMES[i])
        qp.end()
        self.setPixmap(pm)


class CalibrationDialog(QDialog):
    """suggestion: bu video için kayıtlı (önerilen) kalibrasyon varsa 'Önerilen noktaları seç' butonu
    4 noktayı ve ölçüleri tek tıkla doldurur."""

    def __init__(self, frame: np.ndarray, parent=None, suggestion: Calibration | None = None):
        super().__init__(parent)
        self.suggestion = suggestion
        self.setWindowTitle("Kalibrasyon: 4 nokta seçin")
        lay = QVBoxLayout(self)
        lay.setSizeConstraint(QLayout.SetMinimumSize)  # pencere içeriğe göre büyüsün, öğeler üst üste binmesin
        info = QLabel("Yol üzerinde gerçek ölçülerini bildiğiniz bir dikdörtgenin 4 köşesine sırayla tıklayın:\n"
                      "1 uzak-sol → 2 uzak-sağ → 3 yakın-sağ → 4 yakın-sol.  Sağ tık: son noktayı sil.\n"
                      "Örnek: iki şerit çizgisi arası (genişlik), yol boyunca iki kesikli çizgi başı arası (uzunluk).\n"
                      "Ölçüler yaklaşıksa hızlar da yaklaşık olur.")
        info.setWordWrap(False)
        lay.addWidget(info)
        # görüntüyü ekrana sığdır: alttaki ölçü kutuları ve butonlar için ~300 px bırak
        scr = QApplication.primaryScreen().availableGeometry()
        self.img = ClickImage(frame, max_w=scr.width() - 120, max_h=scr.height() - 320)
        lay.addWidget(self.img, alignment=Qt.AlignCenter)
        form = QFormLayout()
        self.w = QDoubleSpinBox(decimals=2, minimum=0.1, maximum=200, value=3.5, suffix=" m")
        self.l = QDoubleSpinBox(decimals=2, minimum=0.1, maximum=500, value=12.0, suffix=" m")
        form.addRow("Genişlik (yola dik, 1→2):", self.w)
        form.addRow("Uzunluk (yol boyunca, 2→3):", self.l)
        lay.addLayout(form)
        bb = QDialogButtonBox()
        self.btn_suggest = QPushButton("★  Önerilen noktaları seç")
        self.btn_suggest.clicked.connect(self.apply_suggestion)
        if suggestion is None:
            self.btn_suggest.setEnabled(False)
            self.btn_suggest.setToolTip("Bu video için kayıtlı/önerilen kalibrasyon yok")
        else:
            self.btn_suggest.setToolTip(suggestion.info.get("aciklama", "Kayıtlı kalibrasyonun noktaları ve ölçüleri"))
        self.ok = bb.addButton("Kalibre et", QDialogButtonBox.AcceptRole)
        bb.addButton("Kalibrasyonsuz (sadece tespit + takip)", QDialogButtonBox.RejectRole)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        row = QHBoxLayout()
        row.addWidget(self.btn_suggest)
        row.addStretch(1)
        row.addWidget(bb)
        lay.addLayout(row)

    def apply_suggestion(self):
        """Önerilen 4 noktayı resme yerleştirir, genişlik ve uzunluğu doldurur."""
        s = self.suggestion
        if s is None:
            return
        self.img.points = [(float(x), float(y)) for x, y in s.image_points]
        self.img._redraw()
        self.w.setValue(float(s.world_points[:, 0].max()))
        self.l.setValue(float(s.world_points[:, 1].max()))

    def _accept(self):
        if len(self.img.points) != 4:
            QMessageBox.warning(self, "Kalibrasyon", "Lütfen 4 nokta seçin.")
            return
        self.accept()

    def result_calibration(self) -> Calibration:
        img = np.array(self.img.points)
        s = self.suggestion
        # Önerilen noktalar ve ölçüler değiştirilmediyse önerilen kalibrasyonun kendisi kullanılır
        # (kutular ölçüleri 2 basamağa yuvarladığı için yeniden hesaplamak sonucu çok az değiştirirdi).
        if (s is not None and len(img) == 4 and np.allclose(img, s.image_points, atol=0.5)
                and abs(self.w.value() - s.world_points[:, 0].max()) < 0.006
                and abs(self.l.value() - s.world_points[:, 1].max()) < 0.006):
            return s
        world = rectangle_world(self.w.value(), self.l.value())
        return Calibration(homography_from_points(img, world), img, world,
                           dict(yontem="4 nokta tıklama (arayüz)", genislik_m=self.w.value(), uzunluk_m=self.l.value()))


# ======================================================================== ana pencere
class ModuleCard(QFrame):
    def __init__(self, num, title, sub):
        super().__init__()
        self.setObjectName("card")
        g = QGridLayout(self)
        g.setContentsMargins(10, 4, 10, 4)
        self.dot = QLabel("●")
        self.title = QLabel(f"<b>{num}. {title}</b>  <span style='color:{MUTED}'>{sub}</span>")
        self.info = QLabel("Bekliyor")
        self.info.setStyleSheet(f"color:{MUTED}")
        self.info.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.info.setMinimumWidth(1)  # dar ekranda uzun durum yazısı paneli genişletmesin
        g.addWidget(self.dot, 0, 0)
        g.addWidget(self.title, 0, 1)
        g.addWidget(self.info, 0, 2)
        g.setColumnStretch(2, 1)
        self.set_state("wait")

    def set_state(self, state, text=None):
        color = {"wait": "#B0B7C3", "run": BLUE, "done": GREEN, "off": "#D9A400"}[state]
        self.dot.setStyleSheet(f"color:{color}; font-size:18px")
        if text is not None:
            self.info.setText(text)
            self.info.setToolTip(text)


class GuessGame(QWidget):
    """Sergi oyunu: bir araç döngüde oynar, ziyaretçi hızını tahmin eder; sonra gerçek hız (döngü sensörü) ve
    PikselRadar tahmini gösterilir. Veri: demo videoları için daha önce üretilmiş outputs/<video>/degerlendirme.csv
    (sistemin resmi sonucu) ve izler.csv (aracın kutusu). Skor outputs/sergi_skor.json'da tutulur."""

    def __init__(self, out_dir: Path, fps: float):
        super().__init__()
        self.out_dir, self.fps = out_dir, fps
        self.score_file = out_dir / "sergi_skor.json"
        self.pool, self.queue, self.cur, self.cap = [], [], None, None
        self.score = self._load_score()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._next_frame)
        self._build()

    # ---------- veri
    def _load_pool(self):
        pool = []
        for xml in sorted(DEMO_DIR.glob("*.xml")):
            video = xml.with_suffix(".mp4")
            d = self.out_dir / xml.stem
            if not (video.exists() and (d / "degerlendirme.csv").exists() and (d / "izler.csv").exists()):
                continue
            res = pd.read_csv(d / "degerlendirme.csv").dropna(subset=["tahmin_kmh"])
            res = res[(res.iz_id >= 0) & res.gercek_kmh.between(15, 90)]
            tracks = pd.read_csv(d / "izler.csv")
            for r in res.itertuples():
                tr = tracks[tracks.id == r.iz_id]
                if len(tr) < 20:
                    continue
                a, b = int(tr.kare.min()), int(tr.kare.max())
                s, e = max(a, int(r.iframe) - 75), min(b, int(r.iframe) + 25)
                if e - s < 20:
                    continue
                boxes = {int(k.kare): (k.x1, k.y1, k.x2, k.y2) for k in tr.itertuples()}
                pool.append(dict(video=str(video), start=s, end=e, boxes=boxes, gercek=float(r.gercek_kmh),
                                 tahmin=float(r.tahmin_kmh), ad=xml.stem))
        return pool

    def _load_score(self):
        try:
            return json.loads(self.score_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return dict(tur=0, ziyaretci=0.0, sistem=0.0, kazanan_sistem=0)

    def _save_score(self):
        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.score_file.write_text(json.dumps(self.score, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    # ---------- arayüz
    def _build(self):
        h = QHBoxLayout(self)
        self.view = QLabel("“Yeni araç”a basın")
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(800, 450)
        self.view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.view.setStyleSheet(f"background:{INK}; color:{PAPER}; border-radius:8px; font-size:18px")
        h.addWidget(self.view, 3)

        panel = QWidget()
        panel.setMinimumWidth(430)
        v = QVBoxLayout(panel)
        title = QLabel("Hızı sen tahmin et!")
        title.setStyleSheet(f"font-size:30px; font-weight:800; color:{INK}")
        v.addWidget(title)
        info = QLabel("Sarı kutudaki aracı izle. Sence kaç km/sa ile gidiyor?\n"
                      "Tahminini yaz, “Göster”e bas: gerçek hızı (yola gömülü sensör)\n"
                      "ve PikselRadar'ın tahminini gör. Kim daha yakın?")
        info.setStyleSheet(f"font-size:15px; color:{MUTED}")
        v.addWidget(info)
        row = QHBoxLayout()
        self.guess = QDoubleSpinBox(decimals=0, minimum=0, maximum=200, value=40, suffix=" km/sa")
        self.guess.setStyleSheet("font-size:26px; padding:6px")
        self.guess.setMinimumHeight(56)
        row.addWidget(self.guess, 1)
        self.btn_show = QPushButton("Göster")
        self.btn_show.setMinimumHeight(56)
        self.btn_show.setStyleSheet(f"font-size:20px; background:{BLUE}")
        row.addWidget(self.btn_show)
        v.addLayout(row)
        self.btn_new = QPushButton("🎲  Yeni araç")
        self.btn_new.setMinimumHeight(48)
        self.btn_new.setStyleSheet("font-size:18px")
        v.addWidget(self.btn_new)

        self.result = QFrame()
        self.result.setObjectName("metric")
        g = QGridLayout(self.result)
        self.r_lbl = {}
        for i, (key, text) in enumerate((("gercek", "Gerçek hız (sensör)"), ("sistem", "PikselRadar"),
                                         ("sen", "Senin tahminin"))):
            name = QLabel(text)
            name.setStyleSheet("font-size:17px")
            val = QLabel("–")
            val.setStyleSheet(f"font-size:30px; font-weight:800; color:{INK}")
            err = QLabel("")
            err.setStyleSheet(f"font-size:15px; color:{MUTED}")
            g.addWidget(name, i, 0)
            g.addWidget(val, i, 1)
            g.addWidget(err, i, 2)
            self.r_lbl[key] = (val, err)
        self.winner = QLabel("")
        self.winner.setWordWrap(True)
        self.winner.setStyleSheet("font-size:20px; font-weight:700")
        g.addWidget(self.winner, 3, 0, 1, 3)
        v.addWidget(self.result)

        self.lbl_score = QLabel("")
        self.lbl_score.setWordWrap(True)
        self.lbl_score.setStyleSheet("font-size:15px")
        v.addWidget(self.lbl_score)
        v.addStretch(1)
        self.btn_reset = QPushButton("Skoru sıfırla")
        self.btn_reset.setStyleSheet(f"background:{MUTED}")
        v.addWidget(self.btn_reset, 0, Qt.AlignRight)
        h.addWidget(panel, 2)

        self.btn_new.clicked.connect(self.new_round)
        self.btn_show.clicked.connect(self.reveal)
        self.btn_reset.clicked.connect(self.reset_score)
        self.btn_show.setEnabled(False)
        self._show_score()

    # ---------- oyun
    def new_round(self):
        if not self.pool:
            self.pool = self._load_pool()
        if not self.pool:
            self.view.setText("Oyun için önce demo videolarından en az birini (SetXX_…s.mp4)\n"
                              "arayüzde bir kez çalıştırın; sonuçlar outputs/ klasörüne kaydedilir.")
            return
        if not self.queue:
            self.queue = list(np.random.permutation(len(self.pool)))
        self.cur = self.pool[self.queue.pop()]
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(self.cur["video"])
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.cur["start"])
        self.frame_no = self.cur["start"]
        for val, err in self.r_lbl.values():
            val.setText("–")
            err.setText("")
        self.winner.setText("")
        self.revealed = False
        self.btn_show.setEnabled(True)
        self.guess.setFocus()
        self.guess.selectAll()
        self.timer.start(int(1000 / self.fps))

    def _next_frame(self):
        if self.cap is None or self.cur is None:
            return
        if self.frame_no > self.cur["end"]:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.cur["start"])
            self.frame_no = self.cur["start"]
        ok, frame = self.cap.read()
        if not ok:
            self.frame_no = self.cur["end"] + 1
            return
        box = self.cur["boxes"].get(self.frame_no)
        if box is not None:
            x1, y1, x2, y2 = (int(round(c)) for c in box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 215, 255), 6)
            label = f"{self.cur['gercek']:.0f} km/sa" if self.revealed else "?  km/sa"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.6, 4)
            ty = max(th + 14, y1)
            cv2.rectangle(frame, (x1, ty - th - 14), (x1 + tw + 14, ty), (0, 215, 255), -1)
            cv2.putText(frame, label, (x1 + 7, ty - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (20, 33, 61), 4, cv2.LINE_AA)
        self.frame_no += 1
        img = to_qimage(frame)
        self.view.setPixmap(QPixmap.fromImage(img).scaled(self.view.size(), Qt.KeepAspectRatio,
                                                          Qt.SmoothTransformation))

    def reveal(self):
        if self.cur is None or self.revealed:
            return
        self.revealed = True
        self.btn_show.setEnabled(False)
        g, t, u = self.cur["gercek"], self.cur["tahmin"], float(self.guess.value())
        es, eu = t - g, u - g
        self.r_lbl["gercek"][0].setText(f"{g:.1f} km/sa")
        self.r_lbl["sistem"][0].setText(f"{t:.1f} km/sa")
        self.r_lbl["sistem"][1].setText(f"fark {es:+.1f}")
        self.r_lbl["sen"][0].setText(f"{u:.0f} km/sa")
        self.r_lbl["sen"][1].setText(f"fark {eu:+.1f}")
        if abs(eu) < abs(es):
            self.winner.setText(f"<span style='color:{GREEN}'>Tebrikler, PikselRadar'ı geçtin! 🎉</span>")
        elif abs(eu) <= 5:
            self.winner.setText(f"<span style='color:{BLUE}'>Çok yakın! Ama PikselRadar daha yakın.</span>")
        else:
            self.winner.setText(f"<span style='color:{RED}'>PikselRadar kazandı.</span> "
                                f"<span style='color:{MUTED}; font-weight:400'>Sen {abs(eu):.0f} km/sa, "
                                f"sistem {abs(es):.1f} km/sa yanıldı.</span>")
        s = self.score
        s["tur"] += 1
        s["ziyaretci"] += abs(eu)
        s["sistem"] += abs(es)
        s["kazanan_sistem"] += int(abs(es) <= abs(eu))
        self._save_score()
        self._show_score()

    def _show_score(self):
        s = self.score
        if not s["tur"]:
            self.lbl_score.setText("<b>Bugünün skoru:</b> henüz tur oynanmadı.")
            return
        self.lbl_score.setText(
            f"<b>Bugünün skoru</b> ({s['tur']} tur): ziyaretçiler ortalama <b>{s['ziyaretci'] / s['tur']:.1f} km/sa</b>, "
            f"PikselRadar ortalama <b>{s['sistem'] / s['tur']:.1f} km/sa</b> yanıldı. "
            f"PikselRadar {s['kazanan_sistem']} / {s['tur']} turu kazandı.")

    def reset_score(self):
        if QMessageBox.question(self, "Skoru sıfırla", "Bugünün skoru silinsin mi?") == QMessageBox.Yes:
            self.score = dict(tur=0, ziyaretci=0.0, sistem=0.0, kazanan_sistem=0)
            self._save_score()
            self._show_score()

    def showEvent(self, e):
        if self.cur is not None:
            self.timer.start(int(1000 / self.fps))
        super().showEvent(e)

    def hideEvent(self, e):
        self.timer.stop()
        super().hideEvent(e)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PikselRadar — Kamera ile Araç Hızı Tahmini")
        self.resize(1680, 980)
        self.cfg = load_config(CONFIG)
        self.video = None
        self.cal = None
        self.bev = None
        self.gt_xml = None
        self.fps = None
        self.roi = tuple(self.cfg["speed"]["roi_y_px"])
        self.thread = None
        self.worker = None
        self.last_result = None
        self._build()

    # ---------------- arayüz iskeleti
    def _build(self):
        root = QWidget()
        v = QVBoxLayout(root)
        bar = QHBoxLayout()
        self.btn_open = QPushButton("📂  Video seç")
        self.btn_start = QPushButton("▶  Başlat")
        self.btn_stop = QPushButton("■  Durdur")
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.lbl_video = QLabel("Henüz video seçilmedi")
        self.lbl_mode = QLabel("")
        for b in (self.btn_open, self.btn_start, self.btn_stop):
            b.setMinimumHeight(38)
            bar.addWidget(b)
        bar.addSpacing(12)
        bar.addWidget(QLabel("Hız sınırı:"))
        self.limit = QDoubleSpinBox(decimals=0, minimum=10, maximum=200, value=self.cfg["speed"]["limit_kmh"],
                                    suffix=" km/sa")
        self.limit.setMinimumHeight(34)
        bar.addWidget(self.limit)
        bar.addSpacing(12)
        self.chk_loop = QCheckBox("Sergi modu (döngü)")
        self.chk_loop.setToolTip("Video bitince sonuçlar birkaç saniye gösterilir, sonra video kendiliğinden baştan başlar.")
        bar.addWidget(self.chk_loop)
        bar.addSpacing(16)
        bar.addWidget(self.lbl_video, 1)
        bar.addWidget(self.lbl_mode)
        v.addLayout(bar)
        self.progress = QProgressBar()
        self.progress.setTextVisible(True)
        v.addWidget(self.progress)

        self.tabs = QTabWidget()
        v.addWidget(self.tabs, 1)
        self.tabs.addTab(self._live_tab(), "Canlı")
        self.tabs.addTab(self._results_tab(), "Sonuçlar")
        self.tabs.addTab(self._compare_tab(), "Gerçek ile karşılaştırma")
        self.game = GuessGame(ROOT / self.cfg["output"]["dir"], self.cfg["video"]["fps"])
        self.tabs.addTab(self.game, "🎯 Hızı tahmin et")
        self.setCentralWidget(root)

        self.btn_open.clicked.connect(self.choose_video)
        self.btn_start.clicked.connect(self.start)
        self.btn_stop.clicked.connect(self.stop)

    def _live_tab(self):
        w = QWidget()
        h = QHBoxLayout(w)
        left = QVBoxLayout()
        self.video_label = QLabel("Video seçip ▶ Başlat'a basın")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(800, 450)
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.video_label.setStyleSheet(f"background:{INK}; color:{PAPER}; border-radius:8px; font-size:16px")
        left.addWidget(self.video_label, 1)
        self.lbl_fps = QLabel("")
        self.lbl_fps.setStyleSheet("font-size:14px")
        left.addWidget(self.lbl_fps)
        h.addLayout(left, 3)

        panel = QWidget()
        panel.setMinimumWidth(430)
        right = QVBoxLayout(panel)
        right.setContentsMargins(0, 0, 0, 0)
        cap = QLabel("<b>Modüller (canlı)</b>")
        right.addWidget(cap)
        self.cards = []
        for num, title, sub in MODULES:
            c = ModuleCard(num, title, sub)
            self.cards.append(c)
            right.addWidget(c)
        bottom = QGridLayout()
        bottom.addWidget(QLabel("<b>Hızı ölçülen araçlar</b>"), 0, 0)
        self.log = QListWidget()
        self.log.setStyleSheet("font-family: Consolas; font-size: 13px")
        bottom.addWidget(self.log, 1, 0)
        cap = QLabel(f"<b>Kuş bakışı</b>  <span style='color:{MUTED}'>piksel → metre</span>")
        cap.setToolTip("Kalibrasyonla (homografi) yukarıdan görünüşe çevrilen yol. Sarı: kalibrasyon dikdörtgeni, "
                       "mavi: ölçüm bölgesi, noktalar: araçların yoldaki konumu ve son 1 saniyelik izi.")
        bottom.addWidget(cap, 0, 1)
        self.bev_label = QLabel(BEV_EMPTY)
        self.bev_label.setAlignment(Qt.AlignCenter)
        self.bev_label.setMinimumSize(180, 200)
        self.bev_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.bev_label.setStyleSheet(f"background:{INK}; color:{PAPER}; border-radius:6px")
        bottom.addWidget(self.bev_label, 1, 1)
        bottom.setRowStretch(1, 1)
        bottom.setColumnStretch(0, 1)
        bottom.setColumnStretch(1, 1)
        right.addLayout(bottom, 1)
        h.addWidget(panel, 2)
        return w

    def _results_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        self.res_summary = QLabel("Video işlendikten sonra sonuçlar burada görünür.")
        self.res_summary.setStyleSheet("font-size:15px")
        self.res_summary.setWordWrap(True)
        v.addWidget(self.res_summary)
        self.res_table = QTableWidget(0, 6)
        self.res_table.setHorizontalHeaderLabels(["Araç ID", "Sınıf", "Hız (km/sa)", "Ölçüm örneği", "İlk görülme (s)", "Durum"])
        self.res_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.res_table.setEditTriggers(QTableWidget.NoEditTriggers)
        v.addWidget(self.res_table, 1)
        return w

    def _compare_tab(self):
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        w = QWidget()
        v = QVBoxLayout(w)
        self.cmp_cards = QHBoxLayout()
        self.metric_labels = {}
        for key, title in (("MAE", "MAE (km/sa)"), ("RMSE", "RMSE (km/sa)"), ("ort", "Ortalama hata"),
                           ("oran5", "|hata| ≤ 5 km/sa"), ("es", "Eşleşen / gerçek araç")):
            f = QFrame()
            f.setObjectName("metric")
            fl = QVBoxLayout(f)
            val = QLabel("–")
            val.setStyleSheet(f"font-size:30px; font-weight:700; color:{INK}")
            fl.addWidget(val)
            fl.addWidget(QLabel(title))
            self.metric_labels[key] = val
            self.cmp_cards.addWidget(f)
        v.addLayout(self.cmp_cards)
        self.cmp_note = QLabel("Video işlendikten sonra, gerçek hız etiketi (yanında aynı adlı .xml) varsa burada "
                               "her araç için gerçek ve tahmin edilen hız karşılaştırılır.")
        self.cmp_note.setWordWrap(True)
        v.addWidget(self.cmp_note)
        h = QHBoxLayout()
        self.cmp_table = QTableWidget(0, 6)
        self.cmp_table.setHorizontalHeaderLabels(["Zaman (s)", "Şerit", "Gerçek (km/sa)", "Tahmin (km/sa)", "Hata (km/sa)", "Araç ID"])
        self.cmp_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.cmp_table.setEditTriggers(QTableWidget.NoEditTriggers)
        h.addWidget(self.cmp_table, 3)
        self.fig = Figure(figsize=(5, 5), dpi=100, facecolor=PAPER)
        self.canvas = FigureCanvasQTAgg(self.fig)
        h.addWidget(self.canvas, 2)
        v.addLayout(h, 1)
        return w

    # ---------------- video seçimi ve kalibrasyon
    def choose_video(self):
        start_dir = str(DEMO_DIR if DEMO_DIR.exists() else ROOT)
        path, _ = QFileDialog.getOpenFileName(self, "Video seç", start_dir, "Video (*.mp4 *.avi *.mov *.mkv *.h264)")
        if path:
            self.load_video(path)

    def load_video(self, path: str, calib: Calibration | None = None, ask: bool = True):
        self.video = path
        p = Path(path)
        xml = p.with_suffix(".xml")
        is_utfpr = xml.exists() or p.name.lower().startswith("set")
        self.gt_xml = str(xml) if xml.exists() else None
        cap = cv2.VideoCapture(path)
        ok, frame = cap.read()
        file_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        if not ok:
            QMessageBox.critical(self, "Hata", "Video okunamadı.")
            return
        if is_utfpr:
            # UTFPR kamerası: önerilen noktalar Set01'den hesaplanan kalibrasyondur (configs/kalibrasyon_utfpr.yaml).
            utfpr_cal = Calibration.load(repo_path(self.cfg["calibration"]["file"]))
            self.fps = self.cfg["video"]["fps"]
            self.roi = tuple(self.cfg["speed"]["roi_y_px"])
            self.cal = calib
            if self.cal is None and not ask:
                self.cal = utfpr_cal
            elif self.cal is None:
                dlg = CalibrationDialog(frame, self, utfpr_cal)
                if dlg.exec() == QDialog.Accepted:
                    self.cal = dlg.result_calibration()
            gt = " + gerçek hızlar" if self.gt_xml else " (gerçek hız yok)"
            if self.cal is None:
                mode = "UTFPR kamerası: kalibrasyon yok, sadece tespit + takip"
            elif self.cal is utfpr_cal:
                mode = "UTFPR kamerası: önerilen kalibrasyon" + gt
            else:
                mode = "UTFPR kamerası: elle seçilen 4 nokta" + gt
        else:
            self.fps = file_fps
            self.roi = (0, frame.shape[0])
            self.cal = calib
            # Önerilen kalibrasyon: önce videonun yanındaki <ad>_kalibrasyon.yaml, yoksa son kaydedilen.
            saved = [f for f in (p.with_name(p.stem + "_kalibrasyon.yaml"),
                                 ROOT / self.cfg["output"]["dir"] / p.stem / "kalibrasyon.yaml") if f.exists()]
            if self.cal is None and ask:
                dlg = CalibrationDialog(frame, self, Calibration.load(saved[0]) if saved else None)
                if dlg.exec() == QDialog.Accepted:
                    self.cal = dlg.result_calibration()
                    out = ROOT / self.cfg["output"]["dir"] / p.stem
                    out.mkdir(parents=True, exist_ok=True)
                    self.cal.save(out / "kalibrasyon.yaml")
            if self.cal is not None:
                # Ölçüm bölgesi: tıklanan dikdörtgenin çevresi. Dikdörtgenden çok uzakta (ufka yakın) homografi
                # anlamsız büyük metre değerleri verir; bu yüzden hız sadece bu bantta ölçülür.
                ys = self.cal.image_points[:, 1]
                top, h = ys.min(), ys.max() - ys.min()
                self.roi = (int(max(0, top - 0.25 * h)), int(frame.shape[0]))
                mode = "Başka video: 4 nokta kalibrasyonu (gerçek hız yok)"
            else:
                mode = "Başka video: kalibrasyon yok, sadece tespit + takip"
        self.bev = None
        self.bev_label.setText(BEV_EMPTY)  # önceki videonun haritasını siler
        if self.cal is not None:
            # UTFPR'nin hazır kalibrasyonunda üç şerit + durma çizgisi görünsün; diğerlerinde dikdörtgenin çevresi
            area = ((-4.5, 7.5), (-1.0, 14.0)) if is_utfpr and self.cal is utfpr_cal else (None, None)
            self.bev = BirdsEyeMap(self.cal, self.roi, frame.shape[1], *area)
            self._show_bev(to_qimage(self.bev.draw(frame)))
        self.lbl_video.setText(f"<b>{p.name}</b>  ·  {frame.shape[1]}×{frame.shape[0]}  ·  {self.fps:.2f} FPS")
        self.lbl_mode.setText(mode)
        self.video_label.setPixmap(QPixmap.fromImage(to_qimage(frame)).scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.btn_start.setEnabled(True)
        for c in self.cards:
            c.set_state("wait", "Bekliyor")
        if self.cal is None:
            for i in (3, 4):
                self.cards[i].set_state("off", "Kalibrasyon yok")
        if not self.gt_xml:
            self.cards[6].set_state("off", "Gerçek hız etiketi yok")

    # ---------------- çalıştırma
    def start(self):
        if not self.video:
            return
        self.log.clear()
        self.res_table.setRowCount(0)
        self.cmp_table.setRowCount(0)
        for lbl in self.metric_labels.values():
            lbl.setText("–")
        self.fig.clear()
        self.canvas.draw()
        self.last_result = None
        self.cfg["speed"]["limit_kmh"] = float(self.limit.value())
        if self.tabs.currentWidget() is not self.game:  # oyun oynanırken sekmeyi değiştirme
            self.tabs.setCurrentIndex(0)
        self.btn_start.setEnabled(False)
        self.btn_open.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress.setValue(0)
        for i, c in enumerate(self.cards):
            if c.info.text().startswith(("Kalibrasyon yok", "Gerçek hız etiketi yok")):
                continue
            c.set_state("run" if i < 6 else "wait", "Başlıyor…" if i < 6 else "Video bitince çalışacak")
        self.thread = QThread()
        self.worker = Worker(self.video, self.cfg, None if self.cal is None else self.cal.H, self.gt_xml,
                             self.fps, self.roi, self.bev)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.frame_ready.connect(self.on_frame)
        self.worker.vehicle_done.connect(self.on_vehicle)
        self.worker.finished.connect(self.on_finished)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.cards[1].set_state("run", "YOLO11 modeli yükleniyor…")
        self.thread.start()

    def stop(self):
        if self.worker:
            self.worker.stop()
            self.btn_stop.setEnabled(False)

    def _show_bev(self, img: QImage):
        self.bev_label.setPixmap(QPixmap.fromImage(img).scaled(self.bev_label.size(), Qt.KeepAspectRatio,
                                                               Qt.SmoothTransformation))

    def on_frame(self, img: QImage, bev: QImage | None, s: dict):
        if bev is not None:
            self._show_bev(bev)
        self.video_label.setPixmap(QPixmap.fromImage(img).scaled(self.video_label.size(), Qt.KeepAspectRatio,
                                                                 Qt.SmoothTransformation))
        if s["toplam"]:
            self.progress.setMaximum(s["toplam"])
            self.progress.setValue(s["kare"])
            self.progress.setFormat(f"Kare {s['kare']} / {s['toplam']}   ({100 * s['kare'] / s['toplam']:.0f}%)")
        ms = s["ms"]
        self.lbl_fps.setText(f"İşleme hızı: <b>{s['fps']:.1f} FPS</b>   ·   video zamanı {s['t']:.1f} s")
        self.cards[0].set_state("run", f"Kare {s['kare']}, t = {s['t']:.2f} s  ·  {ms['okuma']:.1f} ms/kare")
        self.cards[1].set_state("run", f"Bu karede {s['tespit']} araç  ·  {ms['tespit']:.1f} ms/kare")
        self.cards[2].set_state("run", f"Aktif iz {s['aktif']}, toplam ID {s['toplam_id']}  ·  {ms['takip']:.1f} ms")
        if self.cal is not None:
            ex = s["ornek"]
            pos = f"ID {ex[0]} → X = {ex[1][0]:.2f} m, Y = {ex[1][1]:.2f} m" if ex else "araç yok"
            self.cards[3].set_state("run", f"{pos}  ·  {ms['kalibrasyon']:.2f} ms")
            self.cards[4].set_state("run", f"Hızı ölçülen {s['olculen']} araç  ·  {ms['hiz']:.2f} ms")
        self.cards[5].set_state("run", f"Sınırı aşan {s['ihlal']} araç  ·  {ms['cizim']:.1f} ms")

    def on_vehicle(self, tid: int, cls: str, spd: float, viol: bool):
        self.log.insertItem(0, f"ID {tid:>4}  {cls:<10}  {spd:5.1f} km/sa" + ("   ⚠ SINIR AŞILDI" if viol else ""))
        if viol:
            self.log.item(0).setForeground(QColor(RED))

    def on_failed(self, msg: str):
        self._reset_buttons()
        QMessageBox.critical(self, "Hata", msg)

    def _reset_buttons(self):
        self.btn_start.setEnabled(True)
        self.btn_open.setEnabled(True)
        self.btn_stop.setEnabled(False)

    def _switch_tab(self, i: int):
        if self.tabs.currentWidget() is not self.game:
            self.tabs.setCurrentIndex(i)

    def _loop_restart(self):
        if self.chk_loop.isChecked() and self.video and self.btn_start.isEnabled():
            self.start()

    def on_finished(self, r: dict):
        self.last_result = r
        self._reset_buttons()
        self.game.pool = []  # yeni sonuçlar oyuna da girsin
        if self.chk_loop.isChecked() and not r["durduruldu"]:
            QTimer.singleShot(10000, self._loop_restart)
        for i in range(6):
            if not self.cards[i].info.text().startswith("Kalibrasyon yok"):
                self.cards[i].set_state("done", self.cards[i].info.text())
        tracks, veh, res, st = r["tracks"], r["veh"], r["res"], r["stats"]
        head = (f"<b>{Path(self.video).name}</b> — {r['kare']} kare, {r['sure']:.1f} s içinde işlendi "
                f"(ortalama <b>{r['fps']:.1f} FPS</b>)" + (" — <i>kullanıcı tarafından durduruldu</i>" if r["durduruldu"] else "")
                + f".<br>Çıktılar: {r['cikti']}")
        if veh is None:
            ids = tracks.id.nunique() if not tracks.empty else 0
            self.res_summary.setText(head + f"<br>Takip edilen araç (ID): <b>{ids}</b>. "
                                            "Kalibrasyon olmadığı için hız hesaplanmadı.")
        else:
            ok = veh[veh.gecerli]
            self.res_summary.setText(
                head + f"<br>Takip edilen iz: <b>{len(veh)}</b> · hızı ölçülen araç: <b>{len(ok)}</b> · "
                f"ortalama hız: <b>{ok.hiz_kmh.mean():.1f} km/sa</b> · sınırı ({self.cfg['speed']['limit_kmh']} km/sa) "
                f"aşan: <b style='color:{RED}'>{int(veh.ihlal.sum())}</b>")
            self._fill_results(ok, tracks)
        if res is not None and st is not None:
            self.cards[6].set_state("done", f"MAE {st['MAE']:.2f} km/sa · {st['hiz_olculen']}/{st['gt_arac']} araç")
            self._fill_compare(res, st)
            self._switch_tab(2)
        else:
            self.cmp_note.setText("<b>Bu videonun gerçek hız etiketi yok</b> (yanında aynı adlı .xml dosyası yok), "
                                  "bu yüzden karşılaştırma yapılamaz. Karşılaştırma için demo_videolar klasöründeki "
                                  "SetXX_…s.mp4 videolarından birini seçin.")
            self._switch_tab(1)

    def _fill_results(self, ok: pd.DataFrame, tracks: pd.DataFrame):
        first_t = tracks.groupby("id").t.min()
        ok = ok.sort_values("ilk_kare")
        self.res_table.setRowCount(len(ok))
        for i, r in enumerate(ok.itertuples()):
            vals = [r.id, r.sinif, f"{r.hiz_kmh:.1f}", r.ornek_sayisi, f"{first_t.get(r.id, 0):.1f}",
                    "SINIR AŞILDI" if r.ihlal else "normal"]
            for j, val in enumerate(vals):
                it = QTableWidgetItem(str(val))
                it.setTextAlignment(Qt.AlignCenter)
                if r.ihlal:
                    it.setForeground(QColor(RED))
                self.res_table.setItem(i, j, it)

    def _fill_compare(self, res: pd.DataFrame, st: dict):
        self.metric_labels["MAE"].setText(f"{st['MAE']:.2f}")
        self.metric_labels["RMSE"].setText(f"{st['RMSE']:.2f}")
        self.metric_labels["ort"].setText(f"{st['ortalama_hata']:+.2f}")
        self.metric_labels["oran5"].setText(f"%{100 * st['oran_5kmh']:.1f}")
        self.metric_labels["es"].setText(f"{st['eslesen']} / {st['gt_arac']}")
        self.cmp_note.setText("Her satır gerçek hızı endüktif döngü ile ölçülmüş bir araç. "
                              "Hata = tahmin − gerçek. Yeşil: |hata| ≤ 3, turuncu: ≤ 5, kırmızı: > 5 km/sa.")
        self.cmp_table.setRowCount(len(res))
        for i, r in enumerate(res.sort_values("iframe").itertuples()):
            err = r.hata_kmh
            vals = [f"{r.iframe / self.fps:.1f}", r.serit, f"{r.gercek_kmh:.1f}",
                    "—" if np.isnan(r.tahmin_kmh) else f"{r.tahmin_kmh:.1f}",
                    "—" if np.isnan(err) else f"{err:+.1f}", r.iz_id if r.iz_id >= 0 else "eşleşmedi"]
            color = None if np.isnan(err) else (GREEN if abs(err) <= 3 else "#B26B00" if abs(err) <= 5 else RED)
            for j, val in enumerate(vals):
                it = QTableWidgetItem(str(val))
                it.setTextAlignment(Qt.AlignCenter)
                if color and j == 4:
                    it.setForeground(QColor(color))
                    f = it.font()
                    f.setBold(True)
                    it.setFont(f)
                self.cmp_table.setItem(i, j, it)
        t = res.dropna(subset=["tahmin_kmh"])
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor(PAPER)
        lim = (0, max(70, float(t[["gercek_kmh", "tahmin_kmh"]].max().max()) + 5)) if len(t) else (0, 70)
        ax.fill_between(lim, [lim[0] - 5, lim[1] - 5], [lim[0] + 5, lim[1] + 5], color=BLUE, alpha=0.1,
                        linewidth=0, label="±5 km/sa")
        ax.plot(lim, lim, "--", color=MUTED, linewidth=1, label="tahmin = gerçek")
        ax.scatter(t.gercek_kmh, t.tahmin_kmh, s=28, color=BLUE, edgecolors="white", linewidths=0.6,
                   label=f"araç (n = {len(t)})")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("Gerçek hız (km/sa)")
        ax.set_ylabel("Tahmin edilen hız (km/sa)")
        ax.set_title(f"MAE = {st['MAE']:.2f} km/sa", loc="left")
        ax.grid(True, color="#E4E3DF")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        self.fig.tight_layout()
        self.canvas.draw()

    def closeEvent(self, e):
        self.chk_loop.setChecked(False)
        self.game.timer.stop()
        if self.worker:
            self.worker.stop()
        if self.thread and self.thread.isRunning():
            self.thread.quit()
            self.thread.wait(3000)
        super().closeEvent(e)


STYLE = f"""
QWidget {{ font-family: 'Segoe UI'; font-size: 13px; color: {INK}; }}
QMainWindow, QTabWidget::pane {{ background: {PAPER}; }}
QPushButton {{ background: {INK}; color: {PAPER}; border-radius: 6px; padding: 6px 16px; font-weight: 600; }}
QPushButton:disabled {{ background: #B0B7C3; color: #EEE; }}
QPushButton:hover:!disabled {{ background: #1C5CAB; }}
QFrame#card, QFrame#metric {{ background: #FDFCF9; border: 1px solid #D9D6CC; border-radius: 8px; }}
QProgressBar {{ border: 1px solid #D9D6CC; border-radius: 6px; text-align: center; height: 20px; }}
QProgressBar::chunk {{ background: {BLUE}; border-radius: 6px; }}
QTabBar::tab {{ padding: 8px 18px; font-weight: 600; }}
QTabBar::tab:selected {{ background: {PAPER}; border-bottom: 3px solid {BLUE}; }}
QHeaderView::section {{ background: #ECEAE3; padding: 4px; font-weight: 600; border: none; }}
"""


def main(argv=None):
    """Komut satırı seçenekleri (otomatik deneme için):
    --video PATH  --autostart  --screens DIR (ekran görüntüleri)  --calib "x,y;x,y;x,y;x,y" --calib-size W,L
    --quit-when-done
    """
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--video")
    ap.add_argument("--autostart", action="store_true")
    ap.add_argument("--screens")
    ap.add_argument("--calib")
    ap.add_argument("--calib-size")
    ap.add_argument("--quit-when-done", action="store_true")
    args = ap.parse_args(argv)

    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    win = MainWindow()
    win.showMaximized()
    if args.screens:  # ekransız testte ekran küçük; gerçekçi bir pencere boyutu
        win.showNormal()
        win.resize(1536, 860)
    if args.video:
        cal = None
        if args.calib:
            pts = np.array([[float(a) for a in p.split(",")] for p in args.calib.split(";")])
            wv, lv = (float(x) for x in args.calib_size.split(","))
            world = rectangle_world(wv, lv)
            cal = Calibration(homography_from_points(pts, world), pts, world, {})
        win.load_video(args.video, cal, ask=False)
    starter = win.start
    if args.screens:
        sd = Path(args.screens)
        sd.mkdir(parents=True, exist_ok=True)
        shots = {"n": 0}

        def snap(tag):
            win.grab().save(str(sd / f"{shots['n']:02d}_{tag}.png"))
            shots["n"] += 1

        state = {"ticks": 0, "done": False}

        def tick():  # ana iş parçacığında çalışır
            state["ticks"] += 1
            if win.last_result is not None and not state["done"]:
                state["done"] = True
                for i, tag in enumerate(("canli_son", "sonuclar", "karsilastirma")):
                    win.tabs.setCurrentIndex(i)
                    app.processEvents()
                    snap(tag)
                if args.quit_when_done:
                    app.quit()
            elif win.worker and win.last_result is None and state["ticks"] % 15 == 0:
                snap("canli")

        timer = QTimer()
        timer.timeout.connect(tick)
        timer.start(1000)
    if args.video and args.autostart:
        QTimer.singleShot(300, starter)
    return app.exec()
