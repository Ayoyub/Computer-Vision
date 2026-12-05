"""Camera streaming and hand detection threads."""

import time
import threading
import queue

import cv2


class CameraStream:
    """Background thread that reads frames from a camera."""

    def __init__(self, source: int, width: int, height: int):
        self.source = source
        self.width = width
        self.height = height
        self._cap = cv2.VideoCapture(source)
        if self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._frame = None
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while self._running:
            ok, frame = self._cap.read()
            if ok:
                with self._lock:
                    self._frame = frame
            else:
                time.sleep(0.01)

    def read(self):
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def stop(self):
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._cap.release()


class DetectionThread:
    """Background thread that runs MediaPipe hand detection."""

    def __init__(self):
        self._queue = queue.Queue(maxsize=1)
        self._result_queue = queue.Queue(maxsize=1)
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        from src.input.hand_detect import hand_detect, get_landmarker
        from src.utils.kalman import LandmarkSmoother
        from src.core.config import config

        landmarker = get_landmarker()
        smoother = LandmarkSmoother()
        frame_count = 0
        while self._running:
            try:
                frame = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if frame is None:
                self._result_queue.put((None, [], 0, 0))
                continue

            res_frame, hand_data = hand_detect(frame, landmarker, smoother)
            frame_count += 1
            try:
                self._result_queue.put_nowait((res_frame, hand_data, time.monotonic(), frame_count))
            except queue.Full:
                pass

    def submit(self, frame):
        try:
            self._queue.put_nowait(frame)
        except queue.Full:
            pass

    def get_fresh(self):
        try:
            return self._result_queue.get_nowait()
        except queue.Empty:
            return (None, [], 0, 0)

    def stop(self):
        self._running = False
        self.submit(None)
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)