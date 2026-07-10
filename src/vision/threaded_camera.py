import threading

class ThreadedCamera:
    def __init__(self, camera):
        self._camera = camera
        self._lock = threading.Lock()
        self._frame = None
        self._ret = False
        self._running = True
        self._thread = threading.Thread(target=self._update, daemon=True)
        self._thread.start()

    def _update(self):
        while self._running:
            ret, frame = self._camera.read()
            with self._lock:
                self._ret = ret
                self._frame = frame
            if not ret:
                break

    def read(self):
        with self._lock:
            return self._ret, self._frame

    def release(self):
        self._running = False
        self._thread.join(timeout=1)
        self._camera.release()