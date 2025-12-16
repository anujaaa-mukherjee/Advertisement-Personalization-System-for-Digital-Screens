import time
from collections import deque

class PredictionBuffer:
    def __init__(self, max_seconds=5):
        self.max_seconds = max_seconds
        self.buffer = deque()

    def add_prediction(self, label):
        # store (timestamp, label)
        self.buffer.append((time.time(), label))
        self._cleanup()

    def _cleanup(self):
        # keep only recent predictions within max_seconds
        cutoff = time.time() - self.max_seconds
        while self.buffer and self.buffer[0][0] < cutoff:
            self.buffer.popleft()

    def get_all(self):
        return [label for (_, label) in self.buffer]

    def clear(self):
        self.buffer.clear()
