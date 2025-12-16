import cv2
import threading

class AdPlayer:
    def __init__(self):
        self.cap = None
        self.lock = threading.Lock()
        self.current_frame = None
        self.running = False

    def start(self, path):
        self.stop()
        self.cap = cv2.VideoCapture(path)
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            frame = cv2.resize(frame, (400, 400))
            with self.lock:
                self.current_frame = frame
        if self.cap:
            self.cap.release()

    def get_frame(self):
        with self.lock:
            return None if self.current_frame is None else self.current_frame.copy()

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.cap = None
        self.current_frame = None
