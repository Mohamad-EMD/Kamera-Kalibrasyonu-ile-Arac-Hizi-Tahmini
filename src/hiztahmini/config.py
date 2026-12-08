"""YAML yapılandırma dosyasını okuma.

Config içindeki metinlerde "{set}" yer tutucusu kullanılabilir (ör. C:/veri/UTFPR/{set}_video01.h264);
--set Set02 verildiğinde bu yer tutucu doldurulur. Böylece tüm UTFPR videoları tek config ile çalışır.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _fill(obj: Any, values: dict[str, str]) -> Any:
    if isinstance(obj, str):
        for k, v in values.items():
            obj = obj.replace("{" + k + "}", v)
        return obj
    if isinstance(obj, dict):
        return {k: _fill(v, values) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_fill(v, values) for v in obj]
    return obj


def load_config(path: str | Path, set_name: str | None = None) -> dict[str, Any]:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if set_name:
        cfg = _fill(cfg, {"set": set_name})
    cfg["_config_path"] = str(path.resolve())
    return cfg


def repo_path(p: str | Path) -> Path:
    """Göreli yolları depo köküne göre çözer."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p
