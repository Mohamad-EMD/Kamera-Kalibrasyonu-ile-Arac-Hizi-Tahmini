"""Masaüstü arayüzünü başlatır.

    python scripts/arayuz.py

Video seç → ▶ Başlat: modüller canlı çalışır; bitince Sonuçlar ve (gerçek hız etiketi varsa)
Gerçek ile karşılaştırma sekmeleri dolar. Ayrıntı: src/hiztahmini/arayuz.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hiztahmini.arayuz import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
