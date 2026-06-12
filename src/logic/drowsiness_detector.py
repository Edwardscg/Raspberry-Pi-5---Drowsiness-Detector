import time

class DrowsinessDetector:
    def __init__(self, threshold=0.3, seconds=1.5):
        self.threshold = threshold
        self.seconds = seconds
        self.start_time = None

    def update(self, ear):
        if ear < self.threshold:
            if self.start_time is None:
                self.start_time = time.time()
            elif time.time() - self.start_time >= self.seconds:
                return True
        else:
            self.start_time = None

        return False