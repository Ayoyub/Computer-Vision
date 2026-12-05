"""
settings_gui.py — tkinter settings GUI (no new dependencies)
══════════════════════════════════════════════════════════════
Configure:
  • Camera device (enumerated, with live preview)
  • Camera frame rate
  • Display resolution
  • Detection resolution  — fixed OR auto-quality with latency budget
  • One Euro smoothing (jitter/lag tradeoff)

Saves to the same settings file that config.py reads on import,
so the rest of the app picks the values up automatically.

Visual language: dark "control surface" theme matching the app's
TouchDesigner aesthetic — deep navy background, bordered cards per
section, cyan accent, mono readouts for values.

Design tokens are sourced from src/ui/tokens.py (semantic layer).
Tkinter needs hex strings; tokens.py provides BGR tuples for OpenCV.
The hex_color() helper converts BGR → '#RRGGBB'.
"""
import sys
import threading
import time

import cv2
import tkinter as tk
from tkinter import ttk

import settings as st
from src.core.config import config
from src.ui.tokens import hex_color

CAM = config.camera
SMOOTHING = config.smoothing

# Design tokens (from src/ui/tokens.py semantic layer)
# Tokens with WCAG AA contrast on their intended surfaces.
# Tkinter needs hex strings; hex_color() converts from BGR tuples.
BG        = hex_color("surface")      # window background ~#0a0a0a
PANEL     = hex_color("surface_hi")   # card surface ~#1c1412
PANEL_HI  = "#182030"                 # raised surface (combos, slider trough) - tuned for tkinter
BORDER    = hex_color("border")       # card + control borders ~#3c3c3c
TEXT      = hex_color("text")         # primary text ~#dce3dc
TEXT_DIM  = hex_color("text_dim")     # secondary text (WCAG AA on PANEL) #8a93a8
TEXT_FAINT = "#a3adbf"                # captions / helper text - tuned for tkinter
ACCENT    = "#5ec8ff"                 # TD cyan — highlights, focus (single accent) - tuned for tkinter
ACCENT_DK = "#12303f"                 # accent-tinted fill (hover, save button) - tuned for tkinter
ACCENT_TX = hex_color("ok")           # green accent text on dark fills ~#78f272
OK_GREEN  = hex_color("ok")
WARN_YEL  = hex_color("amber")
ERR_RED   = hex_color("danger")

_IS_WIN = sys.platform == "win32"
FAM   = "Segoe UI" if _IS_WIN else "DejaVu Sans"
FAM_M = "Consolas" if _IS_WIN else "DejaVu Sans Mono"

# Display resolution presets: (label, w, h)
DISPLAY_PRESETS = [
    ("720p  — 1280 × 720",  1280, 720),
    ("1080p — 1920 × 1080", 1920, 1080),
    ("900p  — 1600 × 900",  1600, 900),
    ("480p  — 854 × 480",   854, 480),
]

# Detection resolution presets: (label, w, h)
DETECT_PRESETS = [
    ("360p  — 640 × 360",  640, 360),
    ("480p  — 854 × 480",  854, 480),
    ("720p  — 1280 × 720", 1280, 720),
]

# FPS presets
FPS_PRESETS = [30, 60, 90, 120]


class SettingsGUI:
    """Main settings window."""

    def __init__(self, root):
        self.root = root
        self.root.title("Vision AI — Settings")
        self.root.configure(bg=BG)
        self.root.minsize(720, 560)

        # Style
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=PANEL, borderwidth=1, relief="solid")
        style.configure("TLabel", background=PANEL, foreground=TEXT, font=(FAM, 10))
        style.configure("Title.TLabel", background=PANEL, foreground=ACCENT, font=(FAM, 13, "bold"))
        style.configure("Dim.TLabel", background=PANEL, foreground=TEXT_DIM, font=(FAM, 9))
        style.configure("TButton", background=PANEL_HI, foreground=TEXT, font=(FAM, 10), borderwidth=0, padding=8)
        style.map("TButton", background=[("active", ACCENT_DK), ("pressed", ACCENT)])
        style.configure("Accent.TButton", background=ACCENT, foreground="#000", font=(FAM, 10, "bold"))
        style.map("Accent.TButton", background=[("active", "#7ef2b9"), ("pressed", "#4db8e0")])
        style.configure("TCombobox", fieldbackground=PANEL_HI, background=PANEL_HI, foreground=TEXT, font=(FAM, 10))
        style.configure("TSpinbox", fieldbackground=PANEL_HI, background=PANEL_HI, foreground=TEXT, font=(FAM_M, 10))
        style.configure("TScale", background=PANEL, troughcolor=PANEL_HI)
        style.configure("TCheckbutton", background=PANEL, foreground=TEXT, font=(FAM, 10))

        # Layout
        self.canvas = tk.Canvas(root, bg=BG, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(root, orient="vertical", command=self.canvas.yview)
        self.content = ttk.Frame(self.canvas, style="TFrame")

        self.content.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.create_window((0, 0), window=self.content, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        # Mouse wheel scrolling
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        self.canvas.bind_all("<Button-4>", self._on_mousewheel)
        self.canvas.bind_all("<Button-5>", self._on_mousewheel)

        # Build sections
        self._build_camera_section()
        self._build_display_section()
        self._build_detection_section()
        self._build_smoothing_section()

        # Bottom bar
        self._build_bottom_bar()

        # Load current values
        self._load_current()

    def _on_mousewheel(self, event):
        if event.num == 4 or event.delta > 0:
            self.canvas.yview_scroll(-1, "units")
        elif event.num == 5 or event.delta < 0:
            self.canvas.yview_scroll(1, "units")

    def _card(self, parent, title):
        """Create a card frame with title."""
        card = ttk.Frame(parent, style="Card.TFrame", padding=16)
        card.pack(fill="x", padx=16, pady=8)
        ttk.Label(card, text=title, style="Title.TLabel").pack(anchor="w", pady=(0, 12))
        return card

    def _row(self, parent):
        """Create a horizontal row frame."""
        row = ttk.Frame(parent, style="Card.TFrame")
        row.pack(fill="x", pady=6)
        return row

    def _labeled(self, row, text, width=22):
        """Add a label to a row."""
        ttk.Label(row, text=text, width=width, anchor="w", style="TLabel").pack(side="left", padx=(0, 8))
        return row

    def _build_camera_section(self):
        card = self._card(self.content, "📷  Camera")

        # Source
        row = self._row(card)
        self._labeled(row, "Device index")
        self.var_cam_source = tk.IntVar(value=CAM.source)
        self.combo_cam = ttk.Combobox(row, textvariable=self.var_cam_source, width=8, state="readonly")
        self.combo_cam.pack(side="left")
        self.btn_refresh = ttk.Button(row, text="⟳", width=3, command=self._refresh_cameras)
        self.btn_refresh.pack(side="left", padx=(6, 0))
        ttk.Button(row, text="Preview", command=self._preview_camera).pack(side="left", padx=(6, 0))
        self._refresh_cameras()

        # FPS
        row = self._row(card)
        self._labeled(row, "Frame rate")
        self.var_cam_fps = tk.IntVar(value=CAM.camera_fps)
        ttk.Combobox(row, textvariable=self.var_cam_fps, values=FPS_PRESETS, width=8, state="readonly").pack(side="left")

        # Buffer size
        row = self._row(card)
        self._labeled(row, "Buffer size")
        self.var_cam_buf = tk.IntVar(value=CAM.buffer_size)
        ttk.Spinbox(row, from_=1, to=4, textvariable=self.var_cam_buf, width=8).pack(side="left")

    def _refresh_cameras(self):
        """Enumerate available cameras (tries 0-8)."""
        available = []
        for i in range(9):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                cap.release()
                available.append(str(i))
        self.combo_cam["values"] = available
        if available and str(self.var_cam_source.get()) not in available:
            self.var_cam_source.set(int(available[0]))

    def _preview_camera(self):
        """Open a live preview window for the selected camera."""
        idx = self.var_cam_source.get()
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            self._toast("Cannot open camera", ERR_RED)
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
        self._toast(f"Previewing camera {idx} — press ESC to close", ACCENT)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            cv2.putText(frame, f"Camera {idx} — ESC to close", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 2, cv2.LINE_AA)
            cv2.imshow(f"Camera {idx} Preview", frame)
            if cv2.waitKey(1) == 27:
                break
        cap.release()
        cv2.destroyWindow(f"Camera {idx} Preview")

    def _build_display_section(self):
        card = self._card(self.content, "🖥️  Display")

        row = self._row(card)
        self._labeled(row, "Resolution")
        self.var_disp_w = tk.IntVar(value=CAM.display_w)
        self.var_disp_h = tk.IntVar(value=CAM.display_h)
        self.combo_disp = ttk.Combobox(row, width=28, state="readonly")
        self.combo_disp["values"] = [f"{label}" for label, _, _ in DISPLAY_PRESETS]
        self.combo_disp.pack(side="left")
        self.combo_disp.bind("<<ComboboxSelected>>", self._on_disp_preset)

    def _on_disp_preset(self, event=None):
        idx = self.combo_disp.current()
        if idx >= 0:
            _, w, h = DISPLAY_PRESETS[idx]
            self.var_disp_w.set(w)
            self.var_disp_h.set(h)

    def _build_detection_section(self):
        card = self._card(self.content, "🔍  Detection")

        # Auto mode
        row = self._row(card)
        self._labeled(row, "Auto quality")
        self.var_det_auto = tk.BooleanVar(value=CAM.detect_auto)
        ttk.Checkbutton(row, variable=self.var_det_auto, command=self._toggle_detect_auto).pack(side="left")

        # Base resolution
        row = self._row(card)
        self._labeled(row, "Base resolution")
        self.var_det_w = tk.IntVar(value=CAM.detect_w)
        self.var_det_h = tk.IntVar(value=CAM.detect_h)
        self.combo_det = ttk.Combobox(row, width=28, state="readonly")
        self.combo_det["values"] = [f"{label}" for label, _, _ in DETECT_PRESETS]
        self.combo_det.pack(side="left")
        self.combo_det.bind("<<ComboboxSelected>>", self._on_det_preset)

        # Hi resolution
        row = self._row(card)
        self._labeled(row, "Hi resolution")
        self.var_det_hi_w = tk.IntVar(value=CAM.detect_hi_w)
        self.var_det_hi_h = tk.IntVar(value=CAM.detect_hi_h)
        self.combo_det_hi = ttk.Combobox(row, width=28, state="readonly")
        self.combo_det_hi["values"] = [f"{label}" for label, _, _ in DETECT_PRESETS]
        self.combo_det_hi.pack(side="left")
        self.combo_det_hi.bind("<<ComboboxSelected>>", self._on_det_hi_preset)

        # Latency budget
        row = self._row(card)
        self._labeled(row, "Latency budget (ms)")
        self.var_det_budget = tk.IntVar(value=CAM.detect_latency_budget_ms)
        ttk.Spinbox(row, from_=10, to=100, textvariable=self.var_det_budget, width=8, increment=5).pack(side="left")

        self._toggle_detect_auto()

    def _on_det_preset(self, event=None):
        idx = self.combo_det.current()
        if idx >= 0:
            _, w, h = DETECT_PRESETS[idx]
            self.var_det_w.set(w)
            self.var_det_h.set(h)

    def _on_det_hi_preset(self, event=None):
        idx = self.combo_det_hi.current()
        if idx >= 0:
            _, w, h = DETECT_PRESETS[idx]
            self.var_det_hi_w.set(w)
            self.var_det_hi_h.set(h)

    def _toggle_detect_auto(self):
        auto = self.var_det_auto.get()
        state = "normal" if auto else "disabled"
        for w in (self.combo_det_hi, self.combo_det):
            w.configure(state="readonly" if auto else "disabled")

    def _build_smoothing_section(self):
        card = self._card(self.content, "⚡  One Euro Smoothing")

        def add_slider(label, var, from_, to_, resolution=0.01):
            row = self._row(card)
            self._labeled(row, label)
            ttk.Scale(row, from_=from_, to=to_, variable=var, orient="horizontal", length=240).pack(side="left", fill="x", expand=True)
            val_lbl = ttk.Label(row, text="", width=8, anchor="e", style="Dim.TLabel")
            val_lbl.pack(side="left", padx=(8, 0))
            def update(*_):
                val_lbl.config(text=f"{var.get():.2f}")
            var.trace_add("write", update)
            update()
            return var

        self.var_min_cutoff = tk.DoubleVar(value=SMOOTHING.min_cutoff)
        add_slider("min_cutoff", self.var_min_cutoff, 0.5, 10.0)

        self.var_beta = tk.DoubleVar(value=SMOOTHING.beta)
        add_slider("beta", self.var_beta, 0.0, 0.5)

        self.var_d_cutoff = tk.DoubleVar(value=SMOOTHING.d_cutoff)
        add_slider("d_cutoff", self.var_d_cutoff, 0.5, 10.0)

        self.var_jump_ratio = tk.DoubleVar(value=SMOOTHING.jump_ratio)
        add_slider("jump_ratio", self.var_jump_ratio, 0.5, 5.0, resolution=0.1)

    def _build_bottom_bar(self):
        bar = ttk.Frame(self.root, style="TFrame", padding=12)
        bar.pack(fill="x", side="bottom")

        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(bar, textvariable=self.status_var, style="Dim.TLabel").pack(side="left")

        ttk.Button(bar, text="Reset to defaults", command=self._reset_defaults).pack(side="right", padx=6)
        ttk.Button(bar, text="Cancel", command=self.root.destroy).pack(side="right", padx=6)
        ttk.Button(bar, text="Save", style="Accent.TButton", command=self._save).pack(side="right", padx=6)

    def _load_current(self):
        """Load current config values into UI."""
        self.var_cam_source.set(CAM.source)
        self.var_cam_fps.set(CAM.camera_fps)
        self.var_cam_buf.set(CAM.buffer_size)

        self.var_disp_w.set(CAM.display_w)
        self.var_disp_h.set(CAM.display_h)
        for i, (_, w, h) in enumerate(DISPLAY_PRESETS):
            if w == CAM.display_w and h == CAM.display_h:
                self.combo_disp.current(i)
                break

        self.var_det_auto.set(CAM.detect_auto)
        self.var_det_w.set(CAM.detect_w)
        self.var_det_h.set(CAM.detect_h)
        for i, (_, w, h) in enumerate(DETECT_PRESETS):
            if w == CAM.detect_w and h == CAM.detect_h:
                self.combo_det.current(i)
                break
        self.var_det_hi_w.set(CAM.detect_hi_w)
        self.var_det_hi_h.set(CAM.detect_hi_h)
        for i, (_, w, h) in enumerate(DETECT_PRESETS):
            if w == CAM.detect_hi_w and h == CAM.detect_hi_h:
                self.combo_det_hi.current(i)
                break
        self.var_det_budget.set(CAM.detect_latency_budget_ms)

        self.var_min_cutoff.set(SMOOTHING.min_cutoff)
        self.var_beta.set(SMOOTHING.beta)
        self.var_d_cutoff.set(SMOOTHING.d_cutoff)
        self.var_jump_ratio.set(SMOOTHING.jump_ratio)

    def _reset_defaults(self):
        """Reset all fields to built-in defaults."""
        from src.core.config import CameraConfig, SmoothingConfig
        cam_def = CameraConfig()
        sm_def = SmoothingConfig()
        self.var_cam_source.set(cam_def.source)
        self.var_cam_fps.set(cam_def.camera_fps)
        self.var_cam_buf.set(cam_def.buffer_size)
        self.var_disp_w.set(cam_def.display_w)
        self.var_disp_h.set(cam_def.display_h)
        self.var_det_auto.set(cam_def.detect_auto)
        self.var_det_w.set(cam_def.detect_w)
        self.var_det_h.set(cam_def.detect_h)
        self.var_det_hi_w.set(cam_def.detect_hi_w)
        self.var_det_hi_h.set(cam_def.detect_hi_h)
        self.var_det_budget.set(cam_def.detect_latency_budget_ms)
        self.var_min_cutoff.set(sm_def.min_cutoff)
        self.var_beta.set(sm_def.beta)
        self.var_d_cutoff.set(sm_def.d_cutoff)
        self.var_jump_ratio.set(sm_def.jump_ratio)
        self._toast("Reset to defaults", WARN_YEL)

    def _save(self):
        """Save settings to config file."""
        # Update config object
        CAM.source = self.var_cam_source.get()
        CAM.camera_fps = self.var_cam_fps.get()
        CAM.buffer_size = self.var_cam_buf.get()
        CAM.display_w = self.var_disp_w.get()
        CAM.display_h = self.var_disp_h.get()
        CAM.detect_auto = self.var_det_auto.get()
        CAM.detect_w = self.var_det_w.get()
        CAM.detect_h = self.var_det_h.get()
        CAM.detect_hi_w = self.var_det_hi_w.get()
        CAM.detect_hi_h = self.var_det_hi_h.get()
        CAM.detect_latency_budget_ms = self.var_det_budget.get()

        SMOOTHING.min_cutoff = self.var_min_cutoff.get()
        SMOOTHING.beta = self.var_beta.get()
        SMOOTHING.d_cutoff = self.var_d_cutoff.get()
        SMOOTHING.jump_ratio = self.var_jump_ratio.get()

        # Save to disk
        try:
            config.save()
            self._toast("Settings saved ✓", OK_GREEN)
        except Exception as e:
            self._toast(f"Save failed: {e}", ERR_RED)

    def _toast(self, msg, color):
        self.status_var.set(msg)
        # Flash the status label
        def flash():
            pass  # Could animate color here
        self.root.after(2000, lambda: self.status_var.set("Ready"))


def list_cameras(max_index=8):
    """Return list of available camera indices as strings."""
    available = []
    for i in range(max_index + 1):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            cap.release()
            available.append(str(i))
    return available


def open_settings():
    """Open the settings GUI (blocking)."""
    root = tk.Tk()
    app = SettingsGUI(root)
    root.mainloop()


if __name__ == "__main__":
    open_settings()