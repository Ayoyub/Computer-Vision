# Computer-Vision

Hand-controlled virtual reality on a plain webcam — built for HackClub StarDance Challenge 2026.

### Startup calibration

On every launch a calibration screen appears first (same TouchDesigner
look as the main app). It shows your hand with live FIST / PINCH
detection so you can verify the model sees you correctly:

| Step | Action |
|---|---|
| 1 | Show your hand to the camera — the HUD shows `fist` / `pinch` state live |
| 2 | **SPACE** — runs hand-scale calibration + detection benchmark (~5 s, hold still) |
| 3 | Adjust if the model misses your gestures: **↑/↓** = `fist_min_folded` (2 = easy, 3 = default, 4 = strict), **←/→** = pinch on/off ratio (lower = more sensitive) |
| 4 | **SPACE** again (a fresh press, after `✓ READY` appears) — launches the main app |

`ESC` quits at any point. Tuned values apply for the current session.

## Menu — invisible 3D carousel

**Single fist double-tap** (close fist → open → close within 0.3s) opens the carousel:
the options float around a tilted 3D ring, the one nearest your wrist is
largest and brightest. **Point your wrist** to bring an option to the
front, **pinch to select**, double fist again to close without
selecting. The shapes menu uses the same interaction.

## Modes
| Menu option | What it does |
|---|---|
| **Shapes** | Spawn & throw 3D wireframe shapes (sphere / pyramid). Pinch = grab, fist = rotate, 2 hands = scale & move, triple pinch = delete, 2-hand scissor spread = rotation speed. Double fist opens the shape-spawn carousel. |
| **Mouse** | Your index finger drives the system cursor; pinch = click. `C` = recalibrate the active zone. |
| **Glob** | Liquid-metal metaball blob you can push (open hand), attract (fist) and split (pinch). |
| **Quit** | Exit. |

**Double fist = back to the menu** in every mode. `ESC` = menu / quit.

### Settings GUI
```bash
uv run python main.py --settings
```
Opens a tkinter configurator to pick your camera, frame rate, display +
detection resolution, and smoothing. Saved to
`~/.config/computer-vision/settings.json` and applied on every launch.

## Run
```bash
# Clone & enter
git clone https://github.com/Ayoyub/Computer-Vision
cd Computer-Vision

# Install deps once
uv sync

# Configure (optional): pick camera, frame rate, display + detection
# resolution, and smoothing. Saves to ~/.config/computer-vision/settings.json
uv run python main.py --settings

# Run
uv run python main.py
```

The MediaPipe model (`hand_landmarker.task`, ~7.5 MB) is downloaded automatically on first launch.

## Linux Installation

### Fedora / Nobara / RHEL / CentOS
```bash
# System dependencies (MediaPipe, OpenCV, pynput build)
sudo dnf install python3-devel python3-pip opencv opencv-devel mesa-libGL mesa-libGLU libX11-devel libXrandr-devel libXinerama-devel libXcursor-devel libXi-devel

# Wayland mouse support (optional, for mouse mode)
sudo dnf install ydotool
sudo systemctl --user enable --now ydotoold
# Add uinput rule for ydotool
echo 'KERNEL=="uinput", MODE="0660", GROUP="input"' | sudo tee /etc/udev/rules.d/99-uinput.rules
sudo usermod -aG input $USER
# reboot or re-login to apply group changes
```

### Ubuntu / Debian / Linux Mint / Pop!_OS
```bash
# System dependencies
sudo apt update
sudo apt install python3-dev python3-pip python3-venv \
    libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender-dev \
    libgl1-mesa-dev libx11-dev libxrandr-dev libxinerama-dev \
    libxcursor-dev libxi-dev libglib2.0-dev pkg-config \
    libopencv-dev python3-opencv

# Wayland mouse support (optional)
sudo apt install ydotool
sudo systemctl --user enable --now ydotoold
echo 'KERNEL=="uinput", MODE="0660", GROUP="input"' | sudo tee /etc/udev/rules.d/99-uinput.rules
sudo usermod -aG input $USER
# reboot or re-login
```

### Arch Linux / Manjaro / EndeavourOS
```bash
# System dependencies
sudo pacman -S python python-pip opencv python-opencv \
    mesa libglvnd libx11 libxrandr libxinerama libxcursor libxi \
    libglib2.0 libx11-devel libxrandr-devel libxinerama-devel \
    libxcursor-devel libxi-devel python3-dev

# AUR for ydotool (Wayland mouse support)
yay -S ydotool  # or use paru/aura/etc.
systemctl --user enable --now ydotoold
echo 'KERNEL=="uinput", MODE="0660", GROUP="input"' | sudo tee /etc/udev/rules.d/99-uinput.rules
sudo usermod -aG input $USER
# reboot or re-login
```

### openSUSE Tumbleweed / Leap
```bash
# System dependencies
sudo zypper install python3-devel python3-pip \
    Mesa-libGL1 libglib-2_0-0 libX11-6 libXrandr2 libXinerama1 \
    libXcursor1 libXi6 libSM6 libXext6 libXrender1 \
    opencv-devel libopencv4_7 python3-opencv

# Wayland mouse support
sudo zypper install ydotool
systemctl --user enable --now ydotoold
echo 'KERNEL=="uinput", MODE="0660", GROUP="input"' | sudo tee /etc/udev/rules.d/99-uinput.rules
sudo usermod -aG input $USER
# reboot or re-login
```

### Alpine Linux
```bash
# System dependencies
apk add python3-dev py3-pip opencv-dev mesa-dev libx11-dev \
    libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev \
    glib-dev pkgconfig

# Note: ydotool not in main repos; use pynput (X11) or compile ydotool manually
```

### NixOS
```nix
# Add to configuration.nix or use nix-shell:
{ pkgs, ... }:
{
  environment.systemPackages = with pkgs; [
    python3 python3Packages.opencv python3Packages.pynput
    # For Wayland mouse mode:
    ydotool
  ];
  services.udev.rules = ''
    KERNEL=="uinput", MODE="0660", GROUP="input"
  '';
  systemd.user.services.ydotoold = {
    enable = true;
  };
}
```

### Mouse mode on Wayland
For native Wayland input, use ydotool instead of pynput (see distro-specific commands above). The app auto-detects: ydotool → pynput → none (mouse mode disabled gracefully).

### Windows
```cmd
git clone https://github.com/Ayoyub/Computer-Vision
cd Computer-Vision
uv sync
uv run python main.py
```
Mouse input uses pynput natively on Windows (no extra setup).

### macOS
```bash
# System dependencies (via Homebrew)
brew install python3 opencv

# Install deps
uv sync

# Run
uv run python main.py
```
Mouse input uses pynput natively on macOS.

### Permissions (All Linux)
If you get permission errors accessing the camera or input devices:
```bash
# Add user to video and input groups
sudo usermod -aG video,input $USER
# reboot or re-login
```

## Project layout
```
main.py          — radial menu + state machine + shapes mode
startup.py       — startup calibration screen (same TD aesthetic as main app)
shapes_3d.py     — interactive 3D wireframe shapes (TouchDesigner bloom)
hand_detect.py   — MediaPipe detection, stable hand IDs, gestures
kalman_filter.py — One Euro filter (best-in-class jitter/lag tradeoff)
gestures.py      — multi-hand gestures (double-fist, scissor spread)
virt_mouse.py    — cursor control (ydotool / pynput backend)
glob_metal.py    — liquid-metal metaball simulation
td_render.py     — shared bloom / emission rendering pipeline
config.py        — every tunable constant lives here
settings.py      — user settings persistence (JSON, applied on import)
settings_gui.py  — tkinter configurator (--settings flag)
```

## Why these algorithms?
- **MediaPipe HandLandmarker (VIDEO mode)** — benchmarked 2.35× faster on CPU
  than YOLOv11-Pose for hand landmarks (IJSET 2025 dual-pipeline study), and
  far more stable in low light.
- **One Euro filter** (Casiez et al., CHI 2012) — the standard for smoothing
  gesture-control signals: zero-lag at high speed, jitter-free at rest.
  It replaces the fixed-gain Kalman filter and gives strictly better feel.
- **Schmitt-trigger pinch + temporal debounce** — the standard hysteresis
  approach for click gestures (used in production touchless pointer projects)
  to prevent click chatter.
- **Stable hand identity** — hands are matched across frames by wrist
  proximity, so grabbing a shape keeps following the *same* hand even when
  MediaPipe swaps its internal index order.