import time
import cv2
import numpy as np
import dlib
import lgpio

from src.vision.camera import Camera
from src.vision.threaded_camera import ThreadedCamera
from src.vision.face_detector import FaceDetector
from src.vision.landmark_detector import LandmarkDetector
from src.features.eye_metrics import compute_ear
from src.features.ear_smoother import EARSmoother
from src.logic.drowsiness_detector import DrowsinessDetector
from src.hardware.buzzer import Buzzer
from src.logging.data_logger import DataLogger


LEFT_EYE = (42, 48)
RIGHT_EYE = (36, 42)
BUZZER_PIN = 18

EAR_THRESHOLD = 0.25
CONSECUTIVE_FRAMES = 20
DETECTION_SCALE = 0.5           # reduce el frame solo para el detector HOG
DETECT_EVERY_N_FRAMES = 3       # correr detección completa cada 3 frames
BOX_EXPAND_RATIO = 0.15         # margen al reutilizar el último rectángulo


def shape_to_np(shape):
    return np.array([(shape.part(i).x, shape.part(i).y) for i in range(68)])


def expand_rect(rect, ratio, max_w, max_h):
    w = rect.right() - rect.left()
    h = rect.bottom() - rect.top()
    dx = int(w * ratio)
    dy = int(h * ratio)
    return dlib.rectangle(
        max(0, rect.left() - dx),
        max(0, rect.top() - dy),
        min(max_w, rect.right() + dx),
        min(max_h, rect.bottom() + dy),
    )


def scale_rect_up(rect, scale):
    return dlib.rectangle(
        int(rect.left() / scale),
        int(rect.top() / scale),
        int(rect.right() / scale),
        int(rect.bottom() / scale),
    )


class DrowsinessPipeline:

    def __init__(self, prototype_label="FASE2_PI", output_dir="logs"):
        self.h = lgpio.gpiochip_open(0)
        self.buzzer = Buzzer(self.h, BUZZER_PIN)

        self.camera = ThreadedCamera(Camera())
        self.face_detector = FaceDetector()
        self.landmark_detector = LandmarkDetector("models/shape_predictor_68_face_landmarks.dat")
        self.drowsy_detector = DrowsinessDetector(threshold=EAR_THRESHOLD, consecutive_frames=CONSECUTIVE_FRAMES)
        self.ear_smoother = EARSmoother(alpha=0.6)
        self.logger = DataLogger(prototype=prototype_label, output_dir=output_dir)

        self.last_state = None
        self._last_face_rect = None
        self._frames_since_detect = DETECT_EVERY_N_FRAMES  # forzar detección en el frame 1

    def _detect_face(self, gray):
        """Ejecuta el detector HOG (el paso caro) sobre un frame reducido."""
        small_gray = cv2.resize(gray, (0, 0), fx=DETECTION_SCALE, fy=DETECTION_SCALE)
        faces_small = self.face_detector.detect(small_gray)
        if len(faces_small) == 0:
            return None
        biggest = max(faces_small, key=lambda f: f.width() * f.height())
        return scale_rect_up(biggest, DETECTION_SCALE)

    def _get_face_rect(self, gray):
        frame_h, frame_w = gray.shape[:2]

        run_full_detection = (
            self._last_face_rect is None
            or self._frames_since_detect >= DETECT_EVERY_N_FRAMES
        )

        if run_full_detection:
            rect = self._detect_face(gray)
            self._frames_since_detect = 0
            self._last_face_rect = rect
            return rect, True

        self._frames_since_detect += 1
        rect = expand_rect(self._last_face_rect, BOX_EXPAND_RATIO, frame_w, frame_h)
        return rect, False

    def process_next_frame(self):
        start = time.perf_counter()

        ret, frame = self.camera.read()
        if not ret or frame is None:
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_rect, ran_full_detection = self._get_face_rect(gray)
        face_detected = face_rect is not None

        ear_left = ear_right = ear_avg = ear_smoothed = None
        left_eye = right_eye = None
        is_drowsy = False
        consecutive = 0
        latency_ms = None

        if face_detected:
            shape = self.landmark_detector.get_landmarks(gray, face_rect)
            points = shape_to_np(shape)

            left_eye = points[LEFT_EYE[0]:LEFT_EYE[1]]
            right_eye = points[RIGHT_EYE[0]:RIGHT_EYE[1]]

            ear_left = compute_ear(left_eye)
            ear_right = compute_ear(right_eye)
            ear_avg = (ear_left + ear_right) / 2.0
            ear_smoothed = self.ear_smoother.update(ear_avg)

            is_drowsy, consecutive, latency_ms = self.drowsy_detector.update(ear_smoothed)
        else:
            self.drowsy_detector.reset()

        buzzer_toggle_start = None
        if is_drowsy != self.last_state:
            buzzer_toggle_start = time.perf_counter()
            if is_drowsy:
                self.buzzer.on()
            else:
                self.buzzer.off()
            self.last_state = is_drowsy

        frame_time = time.perf_counter() - start

        total_latency_ms = None
        if buzzer_toggle_start is not None and is_drowsy:
            hw_delay_ms = (time.perf_counter() - buzzer_toggle_start) * 1000
            total_latency_ms = (latency_ms or 0) + hw_delay_ms

        self.logger.log_frame(
            frame_processing_time_s=frame_time,
            face_detected=face_detected,
            ear_left=ear_left,
            ear_right=ear_right,
            ear_avg=ear_smoothed,
            ear_threshold=EAR_THRESHOLD,
            eye_state="CLOSED" if (ear_smoothed is not None and ear_smoothed < EAR_THRESHOLD) else "OPEN",
            classification="DROWSY" if is_drowsy else ("BLINK" if consecutive > 0 else "NORMAL"),
            consecutive_low_ear_frames=consecutive,
            buzzer_active=self.buzzer.is_on(),
            time_to_alert_ms=latency_ms,
            total_latency_ms=total_latency_ms,
            tracking_status="OK" if face_detected else "LOST",
        )

        return {
            "frame": frame,
            "face_detected": face_detected,
            "left_eye": left_eye,
            "right_eye": right_eye,
            "ear": ear_smoothed,
            "is_drowsy": is_drowsy,
            "fps_instant": (1.0 / frame_time) if frame_time > 0 else 0.0,
            "ran_full_detection": ran_full_detection,
        }

    def cleanup(self):
        self.camera.release()
        self.buzzer.cleanup()
        lgpio.gpiochip_close(self.h)
        path = self.logger.close()
        return path, self.logger.summary()