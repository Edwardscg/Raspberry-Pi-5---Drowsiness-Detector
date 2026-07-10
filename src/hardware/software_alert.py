import threading
import platform

_IS_WINDOWS = platform.system() == "Windows"

if _IS_WINDOWS:
    import winsound


class SoftwareAlert:
    def __init__(self, frequency_hz=1500, beep_duration_ms=300, pause_ms=200):
        self.frequency_hz = frequency_hz
        self.beep_duration_ms = beep_duration_ms
        self.pause_ms = pause_ms
        self._active = False
        self._thread = None

    def _loop(self):
        while self._active:
            if _IS_WINDOWS:
                winsound.Beep(self.frequency_hz, self.beep_duration_ms)
            else:
                # Respaldo simple para Linux/Mac (beep de terminal)
                print("\a", end="", flush=True)
                threading.Event().wait(self.beep_duration_ms / 1000)
            threading.Event().wait(self.pause_ms / 1000)

    def on(self):
        if not self._active:
            self._active = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def off(self):
        self._active = False

    def is_on(self):
        return self._active

    def cleanup(self):
        self.off()