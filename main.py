import cv2
import numpy as np
import time
import RPi.GPIO as GPIO

from src.vision.camera import Camera
from src.vision.face_detector import FaceDetector
from src.vision.landmark_detector import LandmarkDetector
from src.features.eye_metrics import compute_ear
from src.logic.drowsiness_detector import DrowsinessDetector


def shape_to_np(shape):
    coords = []

    for i in range(68):
        coords.append((shape.part(i).x, shape.part(i).y))

    return np.array(coords)


LEFT_EYE = (42, 48)
RIGHT_EYE = (36, 42)

BUZZER_PIN = 18


def setup_gpio():
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(BUZZER_PIN, GPIO.OUT)
    GPIO.output(BUZZER_PIN, GPIO.LOW)


def cleanup_gpio():
    GPIO.output(BUZZER_PIN, GPIO.LOW)
    GPIO.cleanup()


def main():

    setup_gpio()

    camera = Camera(0)
    face_detector = FaceDetector()

    landmark_detector = LandmarkDetector(
        "models/shape_predictor_68_face_landmarks.dat"
    )

    drowsy_detector = DrowsinessDetector(
        threshold=0.3,
        seconds=1.5
    )

    last_state = None

    try:

        while True:

            ret, frame = camera.read()

            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = face_detector.detect(gray)

            is_drowsy = False

            for face in faces:

                shape = landmark_detector.get_landmarks(
                    gray,
                    face
                )

                points = shape_to_np(shape)

                left_eye = points[LEFT_EYE[0]:LEFT_EYE[1]]
                right_eye = points[RIGHT_EYE[0]:RIGHT_EYE[1]]

                ear = (
                    compute_ear(left_eye)
                    + compute_ear(right_eye)
                ) / 2.0

                is_drowsy = drowsy_detector.update(ear)

                cv2.polylines(
                    frame,
                    [left_eye],
                    True,
                    (0, 255, 0),
                    1
                )

                cv2.polylines(
                    frame,
                    [right_eye],
                    True,
                    (0, 255, 0),
                    1
                )

                cv2.putText(
                    frame,
                    f"EAR: {ear:.2f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

                if is_drowsy:

                    cv2.putText(
                        frame,
                        "Closed Eyes",
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        3
                    )

            if is_drowsy != last_state:

                if is_drowsy:

                    GPIO.output(BUZZER_PIN, GPIO.HIGH)

                    print("1 - SOMNOLENCIA DETECTADA")

                else:

                    GPIO.output(BUZZER_PIN, GPIO.LOW)

                    print("0 - ESTADO NORMAL")

                last_state = is_drowsy

            cv2.imshow("Drowsiness Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cleanup_gpio()

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()