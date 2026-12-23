# Kamera Kalibrasyonu ile Video Görüntülerinden Araç Hızı Tahmini

**Fırat Üniversitesi – Mühendislik Fakültesi – Bilgisayar Mühendisliği**
Bilgisayar Mühendisliği Tasarım Dersi – Takım Çalışması Projesi

**Ekip:** PikselRadar

## Proje Hakkında

Bu proje, sabit açılı bir kameradan elde edilen trafik video kayıtları üzerinden araçların anlık hızlarını, radar veya LiDAR gibi ek bir fiziksel sensöre ihtiyaç duymadan, bilgisayarlı görü ve kamera kalibrasyonu yöntemleriyle tahmin eden bir yazılım sistemi geliştirmeyi amaçlamaktadır.

İki boyutlu görüntülerdeki perspektif bozulması, karayolu üzerindeki bilinen referans geometriler (şerit çizgileri, şerit genişlikleri) kullanılarak hesaplanan homografi matrisi ile giderilir ve piksel koordinatları gerçek dünya metrik koordinatlarına dönüştürülür.

## Hedefler

- YOLO ile araçların (otomobil, otobüs, kamyon) en az %90 doğrulukla tespiti
- ByteTrack ile araç kimliklerinin (ID) kareler boyunca kararlı şekilde takibi
- Homografi ile kuş bakışı (Bird's Eye View) dönüşümü ve piksel → metre haritalama
- Hız tahmininde ortalama mutlak hatanın (MAE) ±5 km/sa altında tutulması
- Standart donanımda en az 20–25 FPS çalışma performansı
- Araç ID, hız ve sınır kutusu bilgilerinin video üzerine yazdırılması, hız ihlallerinin vurgulanması

## Yöntem (Pipeline)

```
video ─► [1] okuma ─► [2] YOLO11 tespit ─► [3] ByteTrack takip ─► [4] homografi (piksel → metre)
      ─► [5] Kalman + pencereli hız ─► [6] video üstüne hız + CSV ─► [7] gerçek hızlarla MAE/RMSE
```

1. **Video okuma** (`video_io.py`): kareler ve zaman damgası `t = kare / FPS`.
2. **Araç tespiti** (`detector.py`): COCO'da eğitilmiş YOLO11s; sadece taşıt sınıfları, sınıftan bağımsız NMS,
   kadraja yeni giren (alt kenara değen) kutular atılır.
3. **Takip** (`tracker.py`): ByteTrack; her araca kalıcı kimlik, 0,5 s'lik kayıp tamponu.
4. **Kalibrasyon** (`calibration.py`): yoldaki iki şerit çizgisi ve durma çizgisine paralel iki satır bir
   dikdörtgen oluşturur → 3×3 homografi `H`. Kutunun alt-orta noktası `H` ile yol düzleminde `(X, Y)` metreye çevrilir.
5. **Hız** (`speed.py`): sabit hız modelli Kalman filtresi `[X, Y, Vx, Vy]` + N karelik pencere
   `v = ‖P(t) − P(t−N)‖ / (N / FPS) × 3,6`; ölçüm bölgesindeki (ROI) hızların medyanı = aracın hızı.
6. **Görselleştirme** (`visualize.py`): `ID 12 | 47 km/sa`, hız sınırını aşanlar kırmızı; `araclar.csv`.
7. **Değerlendirme** (`evaluate.py`): plakanın konumuyla gerçek araç ↔ iz eşleştirmesi; MAE, RMSE.

**Değerlendirme metrikleri:** MAE, RMSE (hız), yakalama oranı (takip), FPS

## Veri

- **UTFPR araç hızı veri seti** (Luvizon, Nassu, Minetto, IEEE T-ITS 2017): sabit kamera, 1920×1080, 30,15 FPS,
  her araç için endüktif döngüyle ölçülmüş gerçek hız. Örnek paket (Set01–Set05, ~7 GB) herkese açık Google Drive'da.
- **Demo videosu** (gerçek hız yok, sadece görsel): Roboflow `vehicles.mp4`.
- Veriler depoya konmaz, varsayılan konum `C:\veri\` (config dosyalarından değiştirilebilir).

## Kurulum (Windows, Python 3.11, NVIDIA GPU)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python scripts/download_data.py --sets 1 2 3 4 5 --demo
```

## Arayüz (demo)

```powershell
python scripts/arayuz.py
```

Windows'ta depo klasöründeki **`Arayuzu_Ac.bat`** dosyasına çift tıklayarak da açılır (`.venv` varsa onu kullanır).

1. **📂 Video seç** → **▶ Başlat**. Canlı sekmede video üzerinde kutular, kimlikler ve hızlar; sağda 7 modülün
   anlık durumu (kare başına süreleriyle), hızı ölçülen araçlar listesi ve **kuş bakışı** harita görünür: homografiyle
   yukarıdan görünüşe çevrilen yol, araçların metre cinsinden konumu ve son 1 saniyelik izi.
2. Video bitince **Sonuçlar** sekmesinde araç başına hız tablosu (sınırı aşanlar kırmızı); videonun yanında aynı adlı
   `.xml` gerçek hız etiketi varsa **Gerçek ile karşılaştırma** sekmesinde MAE/RMSE, araç araç tablo ve grafik.
3. Video seçilince kalibrasyon penceresi açılır: ilk karede yol üzerindeki bir dikdörtgenin 4 köşesine tıklanıp
   gerçek ölçüleri girilir (ya da kalibrasyonsuz, sadece tespit + takip). **★ Önerilen noktaları seç** butonu
   kayıtlı noktaları ve ölçüleri otomatik doldurur: UTFPR videolarında `configs/kalibrasyon_utfpr.yaml`
   (2,82 m × 7,17 m), başka videolarda yanındaki `<video adı>_kalibrasyon.yaml`.
4. **Sergi modu (döngü)** işaretliyse video bitince sonuçlar 10 saniye gösterilir, sonra video baştan başlar.
5. **🎯 Hızı tahmin et** sekmesi (sergi oyunu): bir araç döngüde oynar, ziyaretçi hızını tahmin eder; sonra gerçek hız
   (döngü sensörü) ve sistemin tahmini gösterilir, gün boyu skor tutulur (`outputs/sergi_skor.json`). Araçlar, daha önce
   arayüzde çalıştırılmış demo parçalarının sonuçlarından (`outputs/<video>/degerlendirme.csv`) seçilir.

Demo için kısa parçalar (gerçek hız etiketleriyle): `python scripts/make_clips.py --out <klasör> --clip Set02:285 --seconds 60`
(çıktı: `Set02_285s.mp4` + `Set02_285s.xml`). Herhangi bir video komut satırından da çalıştırılabilir:
`python scripts/run_pipeline.py --config configs/utfpr.yaml --video <video.mp4>`.

## Kullanım

```powershell
# 1) Uçtan uca: video -> takip -> hız -> araclar.csv (+ gerçek hızlarla MAE/RMSE, + hız gösterimli video)
python scripts/run_pipeline.py --config configs/utfpr.yaml --set Set02 --save-video --video-seconds 60

# 2) Sadece tespit + takip (izler.csv, takip.mp4)
python scripts/track_video.py --config configs/utfpr.yaml --set Set01 --save-video

# 3) Kalibrasyon (sadece ayar seti Set01 ile) -> configs/kalibrasyon_utfpr.yaml, outputs/kalibrasyon/
python scripts/calibrate_utfpr.py --config configs/utfpr.yaml --set Set01

# 4) Başka bir kamera için 4 nokta tıklayarak kalibrasyon
python scripts/calibrate_points.py --video <video> --out configs/kalibrasyon_yeni.yaml

# 5) Tüm deneyler, tablolar ve grafikler -> outputs/deneyler/
python scripts/experiments.py --config configs/utfpr.yaml

# İşleme hızı ölçümü ve testler
python scripts/benchmark_fps.py --config configs/utfpr.yaml --set Set01 --frames 600
python -m pytest -q tests
```

Çıktılar (`outputs/<video>/`): `izler.csv` (kare başına kutular), `araclar.csv` (araç başına hız, ihlal),
`anlik_hizlar.csv`, `degerlendirme.csv` (gerçek hızla karşılaştırma), `ozet.json`, `hiz.mp4`.

## Sonuçlar

Ayar seti **Set01** (kalibrasyon ölçeği ve hız parametreleri burada seçildi); **Set02–05** hiç kullanılmadan test edildi.
Gerçek hız: endüktif döngü hız ölçer (UTFPR). Donanım: RTX 4050 Laptop GPU.

| Set | Gerçek hızı bilinen araç | Hızı ölçülen | MAE (km/sa) | RMSE (km/sa) | \|hata\| ≤ 5 km/sa |
|---|---|---|---|---|---|
| Set01 (ayar) | 111 | 111 | 1,54 | 2,21 | %96 |
| Set02 | 198 | 194 | 1,77 | 2,88 | %93 |
| Set03 | 418 | 404 | 1,63 | 2,76 | %96 |
| Set04 | 317 | 306 | 1,82 | 3,31 | %95 |
| Set05 | 795 | 781 | 1,81 | 3,12 | %96 |
| **Test toplamı (Set02–05)** | **1728** | **1685** | **1,77** | **3,05** | **%95** |

- Hedef MAE ≤ 5 km/sa (KG-1) karşılandı. 30 km/sa üstündeki araçlarda MAE 1,2–1,3 km/sa.
- Hatanın çoğu trafik ışığında duran/kalkan yavaş araçlardan (< 30 km/sa, MAE 4,5 km/sa).
- İşleme hızı (video çözme + tespit + takip, tüm videolarda): 29,7–32,2 FPS (KG-3: ≥ 20 FPS). Hız hesabı bunun yanında ihmal edilebilir sürer.
- Kalibrasyon doğrulaması: kalibrasyonda kullanılmayan üçüncü şerit çizgisi kuş bakışında 0,58° içinde paralel,
  şerit genişliği 2,72 ± 0,02 m.

Ayrıntılı deney tabloları: `python scripts/experiments.py --config configs/utfpr.yaml` → `outputs/deneyler/`.

## Proje Durumu

| Modül | Durum |
|---|---|
| 1. Video okuma (`video_io.py`) | ✅ |
| 2. Araç tespiti, YOLO11 (`detector.py`) | ✅ |
| 3. Araç takibi, ByteTrack (`tracker.py`) | ✅ |
| 4. Kalibrasyon / homografi (`calibration.py`) | ✅ |
| 5. Hız kestirimi + Kalman (`speed.py`) | ✅ |
| 6. Görselleştirme + CSV (`visualize.py`) | ✅ |
| 7. Değerlendirme MAE/RMSE (`evaluate.py`) | ✅ |
| Arayüz: canlı demo + karşılaştırma (`arayuz.py`) | ✅ |

## Takım Üyeleri ve Görevler

| Adı Soyadı | Görevi |
|---|---|
| Emre DURU (Takım Kaptanı) | Kamera kalibrasyonu, homografi matrisi hesaplama ve piksel-metre koordinat dönüşümü |
| Muhammed El MUHAMMED | Video veri setlerinin hazırlanması, YOLO ile araç tespiti ve ByteTrack ile nesne takibi |
| Luay HAMU | FPS ve yer değiştirmeye bağlı hız hesaplama, filtreleme algoritmaları ve video üzeri görselleştirme |

## Proje Dosyaları

- **GitHub:** https://github.com/Mohamad-EMD/Kamera-Kalibrasyonu-ile-Arac-Hizi-Tahmini
- **Tanıtım sitesi** (video, çalışma adımları, sonuçlar): https://mohamad-emd.github.io/pikselradar/
- **Google Drive** (videolar, veri setleri ve büyük dosyalar): https://drive.google.com/drive/folders/1B-E84FmoX5287Plz8nCQy2arP01OrQF8

## Haftalık Raporlar

| Hafta | Dosya |
|---|---|
| 1 – Proje Tanımı | [Hafta1_Proje raporu.doc](raporlar/Hafta1_Proje%20raporu.doc) |
| 2 – Gereksinim Analizi | [Hafta2_Proje raporu.doc](raporlar/Hafta2_Proje%20raporu.doc) |
| 3 – Veri Seti Analizi ve Seçimi | [Hafta3_Proje_raporu.docx](raporlar/Hafta3_Proje_raporu.docx) |
| 4 – Model Kurulumu ve Kalibrasyon | [Hafta4_Proje raporu.doc](raporlar/Hafta4_Proje%20raporu.doc) |
| 7 – Takip ve Hız Kestirimi Modülünün Tasarımı | [Hafta7_Proje raporu.doc](raporlar/Hafta7_Proje%20raporu.doc) |
| 8 – Ortam, Veri, Tespit ve Takip Modülleri | [Hafta8_Proje raporu.doc](raporlar/Hafta8_Proje%20raporu.doc) |
| 9 – Sistemin Tamamlanması ve Proje Sonuçları (final) | [Hafta9_Proje raporu.doc](raporlar/Hafta9_Proje%20raporu.doc) |

## Kaynaklar

- Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). *You only look once: Unified, real-time object detection.* CVPR, 779–788.
- Hartley, R., & Zisserman, A. (2003). *Multiple View Geometry in Computer Vision* (2nd ed.). Cambridge University Press.
- Bradski, G. (2000). *The OpenCV Library.* Dr. Dobb's Journal of Software Tools.
