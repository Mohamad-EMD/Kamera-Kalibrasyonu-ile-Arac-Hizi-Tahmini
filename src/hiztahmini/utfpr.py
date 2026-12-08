"""UTFPR veri seti XML etiketlerini (araç, şerit, plaka konumu, gerçek hız) okuma.

XML yapısı (Luvizon vd., 2017):
    <vehicle iframe=".." lane="1..3" moto="True/False" plate="True/False" radar="True/False" sema="..">
        <region x y w h/>                         # plakanın konumu (iframe karesinde, piksel)
        <radar frame_start frame_end speed=".."/> # endüktif döngü ölçümü (km/sa), yoksa hız yok
    </vehicle>
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


@dataclass
class GTVehicle:
    iframe: int            # plakanın ilk görüldüğü kare
    lane: int              # 1 (sol) .. 3 (sağ)
    moto: bool
    plate_xywh: tuple[int, int, int, int]
    speed_kmh: float | None   # döngü ölçümü yoksa None
    frame_start: int | None
    frame_end: int | None

    @property
    def plate_center(self) -> tuple[float, float]:
        x, y, w, h = self.plate_xywh
        return x + w / 2, y + h / 2


def load_gt(path: str | Path) -> tuple[list[GTVehicle], int]:
    """(araç listesi, videodaki toplam kare sayısı) döndürür."""
    root = ET.parse(path).getroot()
    out = []
    for v in root.iter("vehicle"):
        reg = v.find("region")
        rad = v.find("radar")
        out.append(GTVehicle(
            iframe=int(v.get("iframe")),
            lane=int(v.get("lane")),
            moto=v.get("moto") == "True",
            plate_xywh=tuple(int(reg.get(k)) for k in ("x", "y", "w", "h")),
            speed_kmh=float(rad.get("speed")) if rad is not None else None,
            frame_start=int(rad.get("frame_start")) if rad is not None else None,
            frame_end=int(rad.get("frame_end")) if rad is not None else None,
        ))
    vf = root.find("videoframes")
    total = int(vf.get("total")) if vf is not None else 0
    return out, total
