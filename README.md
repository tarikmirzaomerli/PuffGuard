# PuffGuard — Edge AI Sigara, Uyku ve Kabin Güvenliği İzleme Sistemi

PuffGuard; **Raspberry Pi 5 (Raspberry Pi OS 64-bit / ARM64)** üzerinde monitörsüz (`headless`) çalışacak şekilde tasarlanmış, Windows masaüstü ortamlarıyla da uyumlu uçtan uca bir IoT izleme sistemidir. Bilgisayarlı görü (NCNN YOLOv8 + MediaPipe), analog/dijital sensör katmanı (ADS1115 + MQ + DHT22), yerel GPIO aktüatör geri bildirimi (RGB LED + pasif PWM buzzer), MQTT telemetri/komut katmanı ve FastAPI tabanlı web kontrol panelini tek mimaride birleştirir.

---

## 1. Uçtan Uca Mimari

Raspberry Pi 5 üzerindeki tek bir `systemd` servisi (`puffguard.service`) altında şu bileşenler eşzamanlı ve birbirini bloklamadan çalışır:

- **Görüntü İşleme Hattı:** CSI kamera (`Picamera2`, `640x480`, `RGB888`/BGR) veya standart V4L2/OpenCV akışı üzerinden MediaPipe (`mp.solutions` / Tasks API) ile yüz, göz (EAR) ve el-ağız takibi; izole `spawn` alt sürecinde **NCNN YOLOv8** (fallback: ONNX → PyTorch) ile sigara tespiti.
- **Sensör Katmanı (`sensors.py`):** Arka plan iş parçacığında I2C üzerinden `ADS1115` (`0x48`, `A0`) ile MQ-2/MQ-135 voltaj ve 15 saniyelik hibrit dinamik baz kalibrasyonu (`+0.35V`, `[0.85V, 1.15V]` sınırları), ayrıca GPIO 4 üzerinden DHT22 sıcaklık/nem okuması.
- **Yerel Donanım Geri Bildirimi (`hardware_feedback.py`):** Kural tabanlı RGB LED ve 2500 Hz PWM pasif buzzer kontrolü (LLM katmanı aktüatörleri doğrudan tetiklemez).
- **Kayıt ve Depolama Yönetimi:** JPEG sıkıştırmalı 10 saniyelik `deque` ring-buffer ile MP4 kanıt kaydı (`cigarettes-foto/`), SD kart koruması için FIFO kayıt rotasyonu (`MAX_RECORDINGS_MB`, `MAX_RECORDINGS_COUNT`, `MIN_FREE_DISK_MB`) ve `RotatingFileHandler` log rotasyonu (`puffguard.log`).
- **MQTT & Hibrit Kanıt Aktarımı (`mqtt_edge_client.py`):** `paho-mqtt` üzerinden 3 saniyelik telemetri yayını, olay alarmı, uzaktan komut (`SILENCE`, `RECALIBRATE`) dinleme ve PC Dashboard adresine (`.../system/dashboard_url`) HTTP `multipart/form-data` (5 sn timeout) + MQTT Base64 parçalama yedeği ile otomatik MP4 gönderimi.
- **PC Web Dashboard & LLM Danışmanı (`dashboard/`):** FastAPI sunucusu, canlı sensör/olay arayüzü, `<video controls>` kanıt oynatıcısı ve `.env` tabanlı 3 fonksiyonlu LLM danışman servisi (`dashboard/llm_test_logs.json` kayıtlı).

---

## 2. Doğrulanmış Donanım Pin Haritası (Raspberry Pi 5 — BCM GPIO)

| Bileşen | Fiziksel Pin / BCM GPIO | Sürüş / Arayüz | Görev | Ortam Değişkeni |
| :--- | :--- | :--- | :--- | :--- |
| **RGB LED — Kırmızı (R)** | Fiziksel Pin 23 / `GPIO 11` | Dijital (`OutputDevice`) | İhlal / duman alarmı | `PUFFGUARD_RGB_RED_PIN` |
| **RGB LED — Yeşil (G)** | Fiziksel Pin 26 / `GPIO 7` | Dijital (`OutputDevice`) | Normal izleme | `PUFFGUARD_RGB_GREEN_PIN` |
| **RGB LED — Mavi (B)** | Fiziksel Pin 24 / `GPIO 8` | Dijital (`OutputDevice`) | MQ sensör kalibrasyonu | `PUFFGUARD_RGB_BLUE_PIN` |
| **Pasif Buzzer (OUT)** | Fiziksel Pin 22 / `GPIO 25` | PWM (`PWMOutputDevice`, `2500 Hz`, `%50` duty) | Açılış bipi (`startup_beep`) ve sesli alarm | `PUFFGUARD_BUZZER_PIN` |
| **ADS1115 ADC (MQ Sensör)** | I2C1 — Pin 3 (`GPIO 2` SDA), Pin 5 (`GPIO 3` SCL) | I2C (`0x48`) / Kanal `A0` (`MQ_ADS_CHANNEL=0`) | MQ-2 / MQ-135 analog voltaj ve duman/gaz akışı (`2.0 sn` aralık) | `PUFFGUARD_ADS1115_ADDR`, `PUFFGUARD_MQ_ADS_CHANNEL` |
| **DHT22 (Opsiyonel)** | Fiziksel Pin 7 / `GPIO 4` | Dijital 1-Wire (`use_pulseio=False`) | Ortam sıcaklığı ve bağıl nem | `PUFFGUARD_DHT22_GPIO_PIN` |

> **Donanım Notu (SPI0 Çakışma Bilgisi):** `GPIO 7`, `GPIO 8` ve `GPIO 11` pinleri Raspberry Pi üzerinde aynı zamanda `SPI0` hattına (`CE1`, `CE0`, `SCLK`) denk gelir. Mevcut kurulumda yalnızca I2C kullanıldığı için bu pinler sorunsuz çalışır; ileride sisteme bir SPI modülü eklenecekse RGB LED ve buzzer pinleri koda dokunmadan ortam değişkenleri (`PUFFGUARD_RGB_RED_PIN`, `PUFFGUARD_RGB_GREEN_PIN`, `PUFFGUARD_RGB_BLUE_PIN`, `PUFFGUARD_BUZZER_PIN`) üzerinden yeniden eşlenebilir.

---

## 3. Durum Makinesi ve Yerel Donanım Geri Bildirimi

Sistem kural tabanlı deterministik bir durum makinesi izler:

```text
Servis Başlangıcı (startup_beep, 0.15s)
   └─► MQ Sensör Kalibrasyonu (Mavi LED, 0.4s yanıp sönme — 15 sn baz voltaj ölçümü)
          └─► Normal İzleme (Sabit Yeşil LED, buzzer kapalı)
                 └─► Sigara / Duman / İhlal Alarmı (Kırmızı LED 0.2s hızlı yanıp sönme + 2500 Hz PWM buzzer)
                        └─► Alarm tamamlanınca veya SILENCE komutuyla önceki temel duruma dönüş
```

- **Teknik Not:** `hardware_feedback.py` içinde pasif buzzer için mevcut dijital `Buzzer` arayüzünü koruyan `PWMOutputDevice` sarmalayıcısı (Adapter yaklaşımı) kullanılır.
- **Kural Tabanlı Tetikleme Özeti:**
  - **Sigara:** Ağız ROI bölgesinde `conf >= 0.50` ile 3 ardışık pozitif YOLOv8 çıkarımı (15 dk / `900 sn` cooldown, 10 sn MP4 kayıt).
  - **MQ Gaz/Duman:** `voltage >= dynamic_threshold` (`clamp(baz + 0.35V, 0.85V, 1.15V)`, kalibrasyon sırasında `0.95V`, `120 sn` cooldown).
  - **Uyku (EAR):** `EAR < 0.20` kesintisiz `60 sn` (`120 sn` cooldown, 10 sn MP4 kayıt).
  - **Kamera Engelleme / Kopma:** Parlaklık/Canny engel veya sinyal kaybı kesintisiz `60 sn` (`120 sn` cooldown, JPEG kanıt kaydı + 2 sn aralıkla otomatik yeniden bağlanma).

---

## 4. Kurulum ve Çalıştırma

### 1. Depoyu Klonlayın ve Ortam Dosyasını Hazırlayın
```bash
git clone https://github.com/tarikmirzaomerli/PuffGuard.git
cd PuffGuard
cp .env.example .env
```
`.env` içine yalnızca kendi gizli değerlerinizi (`LLM_API_KEY`, `MQTT_TOPIC_PREFIX` vb.) girin; `.env` dosyası `.gitignore` kapsamındadır.

### 2. Bağımlılıkları Yükleyin

**Raspberry Pi 5 (64-bit Headless ARM64):**
```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements-pi.txt
```
Detaylı Raspberry Pi 5 sistem paketleri, I2C/CSI hazırlığı, NCNN/ONNX dışa aktarma ve servis kurulumu için: **[DEPLOY_PI5.md](DEPLOY_PI5.md)**

**Windows / PC Geliştirme ve Web Dashboard:**
```bash
pip install -r requirements.txt
```

### 3. Çalıştırma

**Edge İzleme Süreci:**
```bash
python main.py
```

İsteğe bağlı CLI parametreleri:
```bash
python main.py --headless              # Monitörsüz (headless) modu zorlar (Linux varsayılanı)
python main.py --gui                   # OpenCV önizleme penceresini açar (Windows varsayılanı)
python main.py --camera 0 --fps 18     # Kamera indeksi ve hedef FPS
python main.py --no-tts                # Yerel sesli ikazı devre dışı bırakır
python main.py --enable-sensors        # Donanım sensörlerini etkinleştirir (varsayılan: açık)
python main.py --disable-sensors       # Pasif MockSensorManager kullanır
```

**PC Web Dashboard (FastAPI):**
```bash
python -m uvicorn dashboard.server:app --host 0.0.0.0 --port 8000
```

---

## 5. `systemd` Servis Yönetimi (`puffguard.service`)

Raspberry Pi 5 üzerinde NCNN YOLOv8, MediaPipe, ADS1115 sensör akışı, yerel GPIO geri bildirimi ve MQTT katmanı tek bir `puffguard.service` servisi altında çalışır:

```bash
# Servisi başlatma / durdurma / yeniden başlatma
sudo systemctl start puffguard.service
sudo systemctl stop puffguard.service
sudo systemctl restart puffguard.service

# Servis durumunu kontrol etme ve açılışta otomatik başlatmayı kapatma
sudo systemctl status puffguard.service
sudo systemctl disable puffguard.service

# Canlı log ve çalışma doğrulaması
journalctl -u puffguard.service -f
```

---

## 6. Proje Yapısı

- `main.py` — CLI giriş noktası
- `config.py` — `.env` yükleyici, platform/headless ayarları, sensör/GPIO/MQTT/FIFO sabitleri
- `face_and_hands_tracker.py` — Kamera yakalama (`Picamera2` / OpenCV), MediaPipe, YOLOv8 worker, FIFO kayıt rotasyonu ve ana döngü
- `sensors.py` — ADS1115 (`0x48`, `A0`) + MQ dinamik kalibrasyon + DHT22 (`GPIO 4`) sensör yöneticisi
- `hardware_feedback.py` — RGB LED ve 2500 Hz PWM pasif buzzer kontrol katmanı
- `mqtt_edge_client.py` — MQTT telemetri, uzaktan komut ve hibrit HTTP/MQTT kanıt video yükleyici
- `dashboard/` — FastAPI sunucusu (`server.py`), 3 fonksiyonlu LLM danışmanı (`llm_service.py`), karanlık tema arayüz (`index.html`)
- `requirements.txt` / `requirements-pi.txt` — PC ve Raspberry Pi 5 bağımlılık listeleri
- `DEPLOY_PI5.md` — Raspberry Pi 5 kurulum ve `systemd` dağıtım rehberi
- `cigarettes-foto/` — 10 saniyelik MP4 kanıt videoları ve engel fotoğrafları (FIFO rotasyonlu)
- `puffguard.log` — Dönen sistem ve olay logları (`5 MB × 3`)
