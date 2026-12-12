# PuffGuard - AI-Powered Smoking, Drowsiness & Obstruction Detection System 🚬😴🛡️🗣️

Windows masaüstü ve monitörsüz (**headless**) **Raspberry Pi 5 (64-bit ARM64)** ortamları için tasarlanmış; gerçek zamanlı **sigara tüketimi**, **el-ağız hareketi**, **uyku/uyuşukluk (drowsiness)** ve **kamera güvenlik durumunu** takip eden, güvenli loglama ve yerel **Türkçe sesli ikaz** sunan hibrit yapay zeka sistemi.

---

## ✨ Özellikler

### 1. 🚬 Sigara Tespiti (İki Aşamalı Hibrit & Multiprocessing Mimari)
- **1. Aşama:** MediaPipe Face Mesh & Hands ile hafif ve çerçeve atlamalı (frame-skipping) dudak ve el takibi.
- **2. Aşama:** El ağız bölgesine yaklaştığında tetiklenen, ayrı bir `spawn` arka plan sürecinde çalışan yerel YOLOv8 çıkarımı (`imgsz=320`, `conf >= %50`).
- **Esnek Model Yükleyici:** Sırasıyla `best_ncnn_model/` (ARM64) → `best.onnx` (ONNX Runtime) → `best.pt` (PyTorch fallback) formatlarını otomatik algılar ve yükler.
- **Dinamik 2.2x ROI:** Yüzün kameraya olan mesafesine göre otomatik ölçeklenen adaptif ağız kırpma alanı.
- **Bellek Dostu 10 Saniyelik Video Kaydı:** JPEG sıkıştırmalı `deque` ring-buffer ile olayın **5 saniye öncesi + 5 saniye sonrasını** kapsayan 10 saniyelik MP4 kaydı (`cigarette_video_10s_YYYYMMDD_HHMMSS.mp4`).
- **15 Dakikalık (900 sn) Cooldown:** Üst üste bildirim yağmurunu önleyen soğuma süresi.
- **🗣️ Sesli İkaz:** *"Sigara kullanımı tespit edildi. Kayıt alınıyor."*

### 2. 😴 Uyku & Uyuşukluk Tespiti (1 Dakika Kuralı & EAR Analizi)
- MediaPipe yüz nirengi noktaları üzerinden **EAR (Eye Aspect Ratio)** değerini gerçek zamanlı hesaplar (`EAR < 0.20` ise göz kapalı).
- **1 Dakikalık (60 Saniye) Kesintisiz Alarm:** Gözler aralıksız 60 saniye kapalı kaldığında alarm tetiklenir ve 10 saniyelik kanıt videosu (`sleep_alert_YYYYMMDD_HHMMSS.mp4`) kaydedilir.
- **2 Dakikalık (120 sn) Cooldown:** Uyku alarmları için bağımsız soğuma süresi.
- **🗣️ Sesli İkaz:** *"Lütfen uyanın! Bir dakikadır uyku halindesiniz."*

### 3. 🛡️ Kamera Güvenlik, Engel Kontrolü & Fail-Safe Yeniden Bağlanma
- **Canny Kenar & Parlaklık Analizi:** Kameranın kapatılması, kağıt/bezle engellenmesi veya karartılması 60 saniye sürerse alarm verir ve kanıt fotoğrafı kaydeder. Boş oda / masadan kalkma durumlarında yanlış alarm vermez.
- **Fail-Safe Yeniden Bağlanma:** USB/V4L2 kamera bağlantısı anlık koparsa uygulama çökmez; 2 saniye aralıklarla otomatik olarak yeniden bağlanmayı dener.
- **🗣️ Sesli İkaz:** *"Uyarı! Kamera görüşü engellendi."*

### 4. 🍓 Raspberry Pi 5 (64-bit Headless) & Çapraz Platform Desteği
- **Otomatik Mod Seçimi ([config.py](config.py)):** Linux'ta varsayılan `HEADLESS_MODE = True` (X11/`cv2.imshow` kapalı), Windows'ta `HEADLESS_MODE = False` (GUI önizleme açık).
- **Düşük CPU Tüketimi:** `640x480` çözünürlük, `18 FPS` hedef hız, MediaPipe/YOLO çerçeve atlama ve süreç önceliği optimizasyonu (`nice`).
- **Güvenli Bildirim & Sesli İkaz:** Tüm alarmlar zaman damgalı olarak `puffguard.log` dosyasına ve terminale yazılır; Linux headless ortamda `espeak-ng` veya ses aygıtı yoksa uygulama çökmeden sessiz devam eder.
- **Modüler Donanım Sensör Altyapısı ([sensors.py](sensors.py)):** Varsayılan olarak pasif `MockSensorManager` ile çalışır; ileride Raspberry Pi GPIO/I2C gaz, duman veya sıcaklık sensörlerinin ana kamera döngüsünü bloklamadan eklenmesine hazırdır.

---

## 🛠️ Kurulum ve Çalıştırma

### 1. Repository'yi Klonlayın
```bash
git clone https://github.com/tarikmirzaomerli/PuffGuard.git
cd PuffGuard
```

### 2. Bağımlılıkları Yükleyin

**Windows / Masaüstü (GUI):**
```bash
pip install -r requirements.txt
```

**Raspberry Pi 5 (Raspberry Pi OS 64-bit / Headless ARM64):**
```bash
pip install -r requirements-pi.txt
```
> Raspberry Pi 5 sistem paketleri, ONNX/NCNN model export, `systemd` servisi ve `nohup` arka plan kurulumu için detaylı rehber: **[DEPLOY_PI5.md](DEPLOY_PI5.md)**

### 3. Uygulamayı Başlatın
```bash
python main.py
```

İsteğe bağlı CLI parametreleri:
```bash
python main.py --headless              # Monitörsüz (headless) modu zorlar
python main.py --gui                   # Önizleme penceresini (GUI) zorlar
python main.py --camera 0 --fps 18     # Kamera indeksi ve hedef FPS ayarı
python main.py --no-tts                # Sesli ikazı devre dışı bırakır
python main.py --enable-sensors        # Donanım sensör yöneticisini etkinleştirir
```
*(Windows kullanıcıları doğrudan `run_tracker.bat` dosyasına çift tıklayarak da başlatabilir).*

---

## 📁 Proje Yapısı ve Kayıt Konumları

- `main.py` — CLI giriş noktası
- `config.py` — Çapraz platform & headless yapılandırması (`pathlib.Path`)
- `face_and_hands_tracker.py` — Ana izleme, fail-safe kamera, YOLO multiprocessing worker ve video kayıt motoru
- `sensors.py` — Modüler sensör arayüzü (`MockSensorManager` / `RaspberryPiSensorManager`)
- `requirements-pi.txt` & `DEPLOY_PI5.md` — Raspberry Pi 5 headless bağımlılıkları ve kurulum rehberi
- `cigarettes-foto/` — Otomatik kaydedilen 10 saniyelik MP4 olay videoları ve güvenlik fotoğrafları
- `puffguard.log` — Zaman damgalı sistem ve alarm logları
