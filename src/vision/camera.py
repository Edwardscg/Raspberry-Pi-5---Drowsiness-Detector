from picamera2 import Picamera2
import cv2
import time

class Camera:

    def __init__(self):
        self.picam2 = Picamera2()
        config = self.picam2.create_preview_configuration(
            main={"size": (640, 480)}
        )
        self.picam2.configure(config)
        self.picam2.start()
        time.sleep(2)

    def read(self):
        frame = self.picam2.capture_array()
        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGRA2BGR
        )

        return True, frame

    def release(self):
        self.picam2.stop()