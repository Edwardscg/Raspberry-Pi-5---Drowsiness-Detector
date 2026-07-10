import signal
import time

from src.pipeline.drowsiness_pipeline import DrowsinessPipeline

TEST_DURATION_SECONDS = None  # ej. 300 para sesiones de 5 minutos

class GracefulStop:
    def __init__(self):
        self.stop = False
        signal.signal(signal.SIGINT, self._handle)
        signal.signal(signal.SIGTERM, self._handle)

    def _handle(self, signum, frame):
        self.stop = True


def main():
    stopper = GracefulStop()
    pipeline = DrowsinessPipeline(prototype_label="FASE2_PI_PROD")
    start_time = time.time()

    try:
        while not stopper.stop:
            result = pipeline.process_next_frame()
            if result is None:
                break

            if TEST_DURATION_SECONDS is not None:
                if time.time() - start_time >= TEST_DURATION_SECONDS:
                    break

    finally:
        path, summary = pipeline.cleanup()
        print(f"Log guardado en: {path}")
        print(summary)


if __name__ == "__main__":
    main()