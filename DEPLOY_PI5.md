# PuffGuard — Raspberry Pi 5 (64-bit Headless) Kurulum ve Dağıtım Rehberi

Bu rehber, **PuffGuard** uçtan uca edge servisini (NCNN YOLOv8 + MediaPipe + ADS1115/MQ/DHT22 sensör akışı + RGB LED / PWM buzzer + MQTT istemcisi) monitörsüz (**headless**) **Raspberry Pi 5** (Raspberry Pi OS 64-bit / Debian Bookworm ARM64, Python 3.11+) üzerinde kurma ve `systemd` ile yönetme adımlarını özetler.

---

## 1. Sistem Paketlerini Kurun ve I2C'yi Etkinleştirin

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y \
  python3-venv python3-dev git i2c-tools \
  python3-picamera2 python3-gpiozero python3-lgpio \
  v4l-utils ffmpeg libopenblas-dev \
  espeak-ng alsa-utils
```

I2C arayüzünü etkinleştirip `ADS1115` (`0x48`) adresini doğrulayın:

```bash
sudo raspi-config nonint do_i2c 0
i2cdetect -y 1
```

> **Not:** `espeak-ng` veya ses çıkış aygıtı yoksa uygulama çökmez; yalnızca log düşerek sessiz çalışmaya devam eder.

---

## 2. Doğrulanmış Donanım Pin Haritası (BCM GPIO)

| Bileşen | Fiziksel Pin / BCM GPIO | Sürüş / Arayüz | Görev |
| :--- | :--- | :--- | :--- |
| **RGB LED — Kırmızı (R)** | Fiziksel Pin 23 / `GPIO 11` | Dijital (`OutputDevice`) | İhlal / duman alarmı |
| **RGB LED — Yeşil (G)** | Fiziksel Pin 26 / `GPIO 7` | Dijital (`OutputDevice`) | Normal izleme |
| **RGB LED — Mavi (B)** | Fiziksel Pin 24 / `GPIO 8` | Dijital (`OutputDevice`) | MQ sensör kalibrasyonu |
| **Pasif Buzzer (OUT)** | Fiziksel Pin 22 / `GPIO 25` | PWM (`PWMOutputDevice`, `2500 Hz`, `%50` duty) | Açılış bipi (`startup_beep`) ve sesli alarm |
| **ADS1115 ADC (MQ)** | Pin 3 (`GPIO 2` SDA) / Pin 5 (`GPIO 3` SCL) | I2C1 (`0x48`), Kanal `A0` (`MQ_ADS_CHANNEL=0`) | MQ-2 / MQ-135 voltaj ve dinamik duman algılama |
| **DHT22 (Opsiyonel)** | Fiziksel Pin 7 / `GPIO 4` | Dijital (`use_pulseio=False`) | Sıcaklık ve bağıl nem |

> **Donanım Notu:** `GPIO 7`, `GPIO 8` ve `GPIO 11` pinleri Raspberry Pi üzerinde aynı zamanda `SPI0` hattına denk gelir. Mevcut I2C kurulumunda sorunsuz çalışır; ileride SPI modülü eklenecekse pinler `PUFFGUARD_RGB_RED_PIN`, `PUFFGUARD_RGB_GREEN_PIN`, `PUFFGUARD_RGB_BLUE_PIN` ve `PUFFGUARD_BUZZER_PIN` ortam değişkenleriyle yeniden eşlenebilir.

---

## 3. Kamera ve GPIO İzinlerini Doğrulayın

Kullanıcınızı `video`, `i2c` ve `gpio` gruplarına ekleyin (değişiklikten sonra yeniden oturum açın):

```bash
sudo usermod -aG video,i2c,gpio $USER
v4l2-ctl --list-devices
```

CSI kamera (ör. OV5647) takılıysa `Picamera2` otomatik seçilir; USB kamera kullanılıyorsa `/dev/video0` (`--camera 0`) üzerinden V4L2 ile açılır.

---

## 4. Projeyi Klonlayın, `.env` ve Sanal Ortamı Kurun

```bash
git clone https://github.com/tarikmirzaomerli/PuffGuard.git
cd PuffGuard
cp .env.example .env

python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-pi.txt
```

`--system-site-packages` bayrağı, sistem üzerinden kurulan `python3-picamera2`, `python3-gpiozero` ve `python3-lgpio` paketlerine sanal ortam içinden erişim sağlar.

---

## 5. YOLOv8 Modelini Hazırlayın (Önerilen: NCNN veya ONNX)

Model ağırlıkları `.gitignore` içinde olduğu için `best.pt` dosyasını proje kök klasörüne (`~/PuffGuard/`) kopyalayın. PuffGuard modelleri otomatik olarak şu öncelik sırasıyla yükler:
1. `best_ncnn_model/` (ARM64 CPU için en düşük gecikme)
2. `best.onnx` (ONNX Runtime)
3. `best.pt` (PyTorch fallback)

```bash
source .venv/bin/activate
# NCNN export (ARM64 için önerilen — önce 'pip install ncnn')
python -c "from ultralytics import YOLO; YOLO('best.pt').export(format='ncnn', imgsz=320)"

# Alternatif ONNX export
python -c "from ultralytics import YOLO; YOLO('best.pt').export(format='onnx', imgsz=320)"
```

---

## 6. Manuel Test Çalıştırması

Linux ortamında `HEADLESS_MODE` varsayılan olarak `True` başlar:

```bash
source .venv/bin/activate
python main.py --headless
```

Çıktılar proje kök dizinine göreceli yazılır:
- **Kanıt videoları ve fotoğrafları:** `cigarettes-foto/` (FIFO SD kart rotasyonlu)
- **Sistem ve olay logları:** `puffguard.log` (`RotatingFileHandler`, `5 MB × 3`)

---

## 7. `systemd` Servis Yönetimi (`puffguard.service`)

NCNN YOLOv8, MediaPipe, ADS1115 sensör akışı, yerel GPIO geri bildirimi (RGB LED + 2000 Hz PWM buzzer), MQTT istemcisi **ve gömülü FastAPI Web Dashboard (`http://<PI_IP>:8000`)** aynı `puffguard.service` birimi altında otomatik başlar. Raspberry Pi'ye güç verildiğinde ayrı bir dashboard servisi kurmadan hem izleme hem web arayüzü ayağa kalkar.

`/etc/systemd/system/puffguard.service` dosyasını oluşturun (`User` ve `WorkingDirectory` değerlerini kendi kullanıcınıza göre güncelleyin):

```ini
[Unit]
Description=PuffGuard Headless Edge AI Monitor
After=network-online.target sound.target
Wants=network-online.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/PuffGuard
Environment="PUFFGUARD_HEADLESS=1"
Environment="PYTHONUNBUFFERED=1"
Environment="PUFFGUARD_RGB_RED_PIN=11"
Environment="PUFFGUARD_RGB_GREEN_PIN=7"
Environment="PUFFGUARD_RGB_BLUE_PIN=8"
Environment="PUFFGUARD_BUZZER_PIN=25"
ExecStart=/home/pi/PuffGuard/.venv/bin/python /home/pi/PuffGuard/main.py --headless
Restart=always
RestartSec=5
Nice=10

[Install]
WantedBy=multi-user.target
```

Servisi ilk kez kaydetmek ve açılışta etkinleştirmek için:

```bash
sudo systemctl daemon-reload
sudo systemctl enable puffguard.service
```

Günlük servis yönetimi ve canlı log doğrulaması:

```bash
sudo systemctl start puffguard.service
sudo systemctl stop puffguard.service
sudo systemctl restart puffguard.service
sudo systemctl status puffguard.service
sudo systemctl disable puffguard.service

# Canlı servis akışını doğrulama
journalctl -u puffguard.service -f
```
