"""UTFPR videolarından kısa demo parçaları keser; her parçanın gerçek hız etiketlerini (XML) de
parçaya göre kaydırarak yanına yazar. Arayüzde demo için kullanılır.

Örnek:
    python scripts/make_clips.py --out "C:/.../demo_videolar" --clip Set02:285 --clip Set03:135 --seconds 60

Çıktı: <out>/<SetXX>_<başlangıç>s.mp4 ve aynı adla .xml (UTFPR biçiminde, kare numaraları parçaya göre).
Video, H.264 (yüksek kalite, CRF 16) ve 30,15 FPS olarak yazılır.
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import imageio_ffmpeg

FPS = 30.15
SRC = "C:/veri/UTFPR/{set}_video01.{ext}"


def cut_xml(src_xml: str, out_xml: Path, f0: int, f1: int) -> tuple[int, int]:
    """[f0, f1) aralığındaki araçları alır; ölçüm penceresi parçanın içinde kalanları tutar."""
    root = ET.parse(src_xml).getroot()
    gt = root.find("gtruth")
    keep, with_speed = [], 0
    for v in list(gt):
        rad = v.find("radar")
        start = int(v.get("iframe"))
        end = int(rad.get("frame_end")) if rad is not None else start
        if start < f0 or end >= f1:
            continue
        v.set("iframe", str(start - f0))
        if rad is not None:
            rad.set("frame_start", str(int(rad.get("frame_start")) - f0))
            rad.set("frame_end", str(end - f0))
            with_speed += 1
        keep.append(v)
    out = ET.Element("GroundTruthRoot")
    g = ET.SubElement(out, "gtruth")
    g.extend(keep)
    ET.SubElement(out, "videoframes", total=str(f1 - f0))
    ET.SubElement(out, "kaynak", video=Path(src_xml).name, ilk_kare=str(f0), son_kare=str(f1 - 1))
    ET.indent(out)
    ET.ElementTree(out).write(out_xml, encoding="utf-8", xml_declaration=True)
    return len(keep), with_speed


def cut_video(src: str, out: Path, f0: int, n: int) -> int:
    cap = cv2.VideoCapture(src)
    for _ in range(f0):
        if not cap.grab():
            raise SystemExit("Video beklenenden kısa")
    ok, frame = cap.read()
    h, w = frame.shape[:2]
    writer = imageio_ffmpeg.write_frames(str(out), (w, h), fps=FPS, codec="libx264", quality=None,
                                         pix_fmt_in="bgr24", macro_block_size=1,
                                         output_params=["-crf", "16", "-preset", "medium"])
    writer.send(None)
    written = 0
    while ok and written < n:
        writer.send(frame.tobytes())
        written += 1
        ok, frame = cap.read()
    writer.close()
    cap.release()
    return written


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip", action="append", required=True, help="SetXX:başlangıç_saniyesi")
    ap.add_argument("--seconds", type=float, default=60)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n = int(round(args.seconds * FPS))
    for c in args.clip:
        s, start = c.split(":")
        f0 = int(round(float(start) * FPS))
        name = f"{s}_{int(float(start))}s"
        nv, ns = cut_xml(SRC.format(set=s, ext="xml"), out / f"{name}.xml", f0, f0 + n)
        w = cut_video(SRC.format(set=s, ext="h264"), out / f"{name}.mp4", f0, n)
        print(f"{name}.mp4: {w} kare ({w / FPS:.1f} s), etiketli araç {nv}, gerçek hızı olan {ns}")


if __name__ == "__main__":
    main()
