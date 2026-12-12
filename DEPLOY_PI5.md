# PuffGuard — Raspberry Pi 5 (64-bit Headless) Kurulum ve Dağıtım Rehberi

Bu rehber, **PuffGuard** uygulamasını monitörsüz (**headless**) çalışan **Raspberry Pi 5** (Raspberry Pi OS 64-bit / Debian Bookworm ARM64, Python 3.11+) üzerinde düşük CPU kullanımı ve kesintisiz arka plan çalışması için kurma adımlarını özetler.

---

## 1. Sistem Paketlerini Kurun

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y \
  python3-venv python3-dev git \
  python3-picamera2 v4l-utils ffmpeg libopenblas-dev \
  espeak-ng alsa-utils
```

> **Not:** `espeak-ng` kurulu değilse veya ses çıkış aygıtı yoksa PuffGuard çökmez; sessizce log düşerek çalışmaya devam eder.

---

## 2. Kamera Erişimini Doğrulayın (V4L2)

Kullanıcınızı `video` grubuna ekleyin (değişiklikten sonra yeniden oturum açın):

```bash
sudo usermod -aG video $USER
v4l2-ctl --list-devices
```

USB kamera genellikle `/dev/video0` (`--camera 0`) olarak görünür. Farklı bir indeksteyse `PUFFGUARD_CAMERA_INDEX` ortam değişkeni veya `--camera <index>` parametresi ile belirtebilirsiniz.

---

## 3. Projeyi Klonlayın ve Sanal Ortamı Kurun

```bash
git clone https://github.com/tarikmirzaomerli/PuffGuard.git
cd PuffGuard

python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-pi.txt
```

---

## 4. YOLOv8 Modelini Yerleştirin (Önerilen: NCNN veya ONNX)

Model dosyası `.gitignore` içinde olduğu için `best.pt` (veya `best.onnx`) dosyasını proje kök klasörüne (`~/PuffGuard/`) kopyalayın.

PuffGuard modelleri otomatik olarak şu öncelik sırasıyla yükler ve biri eksik/uyumsuzsa sonraki formata düşer:
1. `best_ncnn_model/` (ARM64 CPU için en hızlı seçenek)
2. `best.onnx` (ONNX Runtime)
3. `best.pt` (PyTorch fallback)

Raspberry Pi 5 üzerinde `best.pt` dosyasından hızlı **ONNX** veya **NCNN** export almak için:

```bash
source .venv/bin/activate
# ONNX (imgsz=320)
python -c "from ultralytics import YOLO; YOLO('best.pt').export(format='onnx', imgsz=320)"

# Opsiyonel NCNN (ARM64 için maksimum performans — önce 'pip install ncnn')
python -c "from ultralytics import YOLO; YOLO('best.pt').export(format='ncnn', imgsz=320)"
```

---

## 5. Hızlı Test Çalıştırması (Headless)

Linux ortamında `HEADLESS_MODE` otomatik olarak `True` başlar (`cv2.imshow` / X11 çağrılmaz):

```bash
source .venv/bin/activate
python main.py
```

İsteğe bağlı CLI parametreleri:
- `python main.py --headless --camera 0 --fps 18`
- `python main.py --no-tts` (sesli ikazı tamamen kapatır)
- `python main.py --enable-sensors` (gelecekteki I2C/GPIO sensör yöneticisini etkinleştirir)

Kayıtlar ve loglar proje klasörüne göreceli olarak yazılır:
- **Olay videoları ve kareleri:** `cigarettes-foto/`
- **Sistem & alarm logları:** `puffguard.log`

---

## 6. Arka Planda Çalıştırma

### Seçenek A: `systemd` Servisi (Önerilen — Otomatik Başlatma & Çökme Kurtarma)

`/etc/systemd/system/puffguard.service` dosyasını oluşturun (`<KULLANICI>` ve proje yolunu kendi kullanıcınıza göre güncelleyin, örn. `pi`):

```ini
[Unit]
Description=PuffGuard Headless AI Monitor
After=network.target sound.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/PuffGuard
Environment="PUFFGUARD_HEADLESS=1"
Environment="PYTHONUNBUFFERED=1"
ExecStart=/home/pi/PuffGuard/.venv/bin/python /home/pi/PuffGuard/main.py --headless
Restart=always
RestartSec=5
Nice=10

[Install]
WantedBy=multi-user.target
```

Servisi etkinleştirip başlatın:

```bash
sudo systemctl daemon-reload
sudo systemctl enable puffguard.service
sudo systemctl start puffguard.service
```

Durum ve canlı log takibi:

```bash
sudo systemctl status puffguard.service
journalctl -u puffguard.service -f
tail -f ~/PuffGuard/puffguard.log
```

### Seçenek B: `nohup` ile Hızlı Arka Plan Çalıştırma

```bash
cd ~/PuffGuard
nohup .venv/bin/python main.py --headless >/dev/null 2>&1 &
tail -f puffguard.log
```

Durdurmak için:

```bash
pkill -SIGTERM -f "main.py"
```
