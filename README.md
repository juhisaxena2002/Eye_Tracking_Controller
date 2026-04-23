# 👁️ Eye Control System

Control your computer with **eye movements** and **blinks** — no hands needed.

---

## Features

| Action | Trigger |
|--------|---------|
| Move cursor | Look around the screen |
| Left click | Single blink |
| Double click | Two quick blinks (< 350ms apart) |
| Scroll up/down | Look at top/bottom edge |
| Scroll left/right | Look at left/right edge |
| Pause system | Press `P` |
| Recalibrate | Press `C` |
| Toggle debug | Press `D` |
| Quit | Press `Q` |

---

## Installation

### Step 1 — Python (3.9 or 3.10 recommended)
Download from https://www.python.org/downloads/

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

Or install manually:
```bash
pip install mediapipe opencv-python pyautogui numpy scipy
```

### Step 3 — Linux only (if needed)
```bash
sudo apt-get install python3-xlib scrot
pip install python-xlib
```

---

## Running

### Quick test first (verify blink detection works)
```bash
python test_blink.py
```
Blink at the camera. You should see "click" or "DOUBLE CLICK!" text flash.

### Full system
```bash
python main.py
```

### Options
```bash
python main.py --camera 0          # use camera index 0 (default)
python main.py --skip-calibration  # skip 9-point calibration
python main.py --debug             # show eye landmark overlay
python main.py --sensitivity 1.2   # increase cursor sensitivity
```

---

## Calibration

On first run, a **9-point calibration** screen appears:

1. A dot appears at different positions on screen
2. **Look directly at the dot** and hold your gaze
3. The dot fills up and turns **green** when enough samples collected
4. Repeat for all 9 dots (~30 seconds total)

Tips:
- Sit ~50–70 cm from screen
- Keep head relatively still during calibration
- Good lighting helps — avoid backlighting
- Recalibrate with `C` if accuracy drifts

---

## Project Structure

```
eye_control/
├── main.py                   ← Entry point (run this)
├── test_blink.py             ← Standalone blink test
├── requirements.txt
└── modules/
    ├── face_mesh.py          ← MediaPipe face landmark detection
    ├── blink_detector.py     ← EAR-based blink detection
    ├── gaze_estimator.py     ← Iris position → screen gaze
    ├── calibrator.py         ← 9-point calibration screen
    ├── cursor_controller.py  ← pyautogui mouse/click control
    ├── smoother.py           ← Gaze smoothing (EMA / Kalman)
    └── overlay.py            ← Debug overlay renderer
```

---

## How It Works

### 1. Face Mesh Detection
MediaPipe's Face Mesh model detects **478 3D landmarks** on your face at 30fps, including precise **iris landmarks** (points 468–477).

### 2. Eye Aspect Ratio (EAR)
```
EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
```
Uses 6 eye boundary points. EAR ≈ 0.30 when open, drops below 0.20 on blink.

### 3. Iris Tracking → Gaze
The iris center position is measured as a ratio within the eye bounding box:
```
gaze_x = (iris_x - eye_left) / eye_width
gaze_y = (iris_y - eye_top)  / eye_height
```
This is averaged across both eyes.

### 4. Calibration Transform
A 9-point calibration maps raw gaze ratios → screen coordinates using a least-squares affine transform.

### 5. Smoothing
An exponential moving average (EMA) filter reduces jitter:
```
smoothed = α * raw + (1-α) * previous
```
α = 0.35 by default.

---

## Troubleshooting

**Camera not found**
- Try `--camera 1` or `--camera 2`
- Check camera permissions (macOS: System Preferences → Privacy → Camera)

**Cursor jumps around**
- Improve lighting — avoid bright light behind you
- Reduce `--sensitivity` (e.g. `0.7`)
- Recalibrate with `C`

**Blinks not detected / clicking too often**
- Edit `blink_detector.py` → adjust `ear_threshold` (try 0.18–0.22)
- Adjust `consec_frames` (increase to 3 for stricter detection)

**Gaze accuracy is off**
- Recalibrate (press `C`)
- Sit at consistent distance
- Check `--debug` to see iris tracking quality

**Linux: pyautogui error**
```bash
sudo apt-get install scrot python3-xlib
export DISPLAY=:0
```

---

## Customization

### Change double-blink timing
In `main.py`:
```python
blink_detector = BlinkDetector(double_blink_window=0.4)  # increase window
```

### Change smoothing
In `main.py`:
```python
smoother = GazeSmoother(method="kalman")     # smoother but more lag
smoother = GazeSmoother(alpha=0.5)           # faster response, more jitter
```

### Add custom blink actions
In `main.py` after blink detection:
```python
if blink_state["double_blink"]:
    # Your custom action here
    pyautogui.hotkey('ctrl', 'c')   # e.g. copy on double blink
```

---

## Hardware Requirements

- Webcam (720p minimum, 1080p recommended)
- CPU: Any modern processor (Intel i5+ / Ryzen 5+)
- RAM: 2GB free
- OS: Windows 10+, macOS 10.15+, Ubuntu 18.04+
- Python: 3.9 or 3.10

---

## License
MIT — free to use, modify, and share.
