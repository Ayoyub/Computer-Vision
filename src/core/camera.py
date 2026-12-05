"""Unified camera opening.

Single source of truth for ``_open_camera`` — previously duplicated in
``startup.py`` and ``settings_gui.py`` (and a third variant inside the
benchmark/calibration helpers). All three now call :func:`open_camera`.

V4L2 devices frequently fail the first open/read right after a previous
capture was released, so the helper retries a few times with a settle
delay and primes the pipeline with one read before declaring success.

Arguments are validated: ``idx`` must be a small non-negative int (a
``"http://…"`` string would otherwise be interpreted by OpenCV as a
stream/file path), geometry/fps must be positive, and failed attempts
are released so a bad probe never leaks a device handle.
"""

from __future__ import annotations

import time

import cv2


def _valid_int(v, lo, hi):
    return isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi


def open_camera(
    idx: int,
    width: int,
    height: int,
    fps: int,
    *,
    attempts: int = 4,
    settle_s: float = 0.4,
    prime_s: float = 0.15,
    backend: int = cv2.CAP_ANY,
) -> cv2.VideoCapture | None:
    """Open camera *idx* at *width*×*height* / *fps*, or return None.

    Retries *attempts* times; each attempt sets the requested geometry,
    primes one frame, and returns the capture only if a frame arrives.
    Invalid arguments return None without touching the device.
    """
    if not _valid_int(idx, 0, 16):
        return None
    if not _valid_int(width, 1, 7680) or not _valid_int(height, 1, 4320):
        return None
    if not _valid_int(fps, 1, 240):
        return None
    attempts = int(attempts) if isinstance(attempts, (int, float)) and attempts == attempts else 4
    attempts = min(max(attempts, 1), 10)
    settle_s = max(0.0, min(float(settle_s) if isinstance(settle_s, (int, float)) else 0.4, 5.0))
    prime_s = max(0.0, min(float(prime_s) if isinstance(prime_s, (int, float)) else 0.15, 5.0))
    for attempt in range(attempts):
        cap = None
        try:
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                cap.set(cv2.CAP_PROP_FPS, fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                time.sleep(prime_s)
                ok, _ = cap.read()
                if ok:
                    return cap
            cap.release()
        except Exception:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
        if attempt < attempts - 1:
            time.sleep(settle_s)
    return None