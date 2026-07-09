"""
data_logger.py

Módulo de registro (Data Logging) para el sistema de detección de somnolencia.
Genera un archivo CSV por sesión de prueba, con una fila por frame procesado,
listo para ser analizado posteriormente en Google Colab (pandas / matplotlib).

Se usa igual en las tres fases del prototipo (ALFA, FASE1, FASE2); lo único
que cambia es el parámetro `prototype` que se le pasa al instanciarlo, para
poder concatenar y comparar los tres datasets después.
"""

import csv
import os
import time
from datetime import datetime


class DataLogger:

    FIELDNAMES = [
        "timestamp",
        "frame_number",
        "elapsed_time_s",
        "frame_processing_time_ms",
        "fps_instant",
        "fps_average",
        "system_state",
        "face_detected",
        "tracking_status",
        "ear_left",
        "ear_right",
        "ear_avg",
        "ear_threshold",
        "eye_state",
        "classification",
        "consecutive_low_ear_frames",
        "buzzer_active",
        "time_to_alert_ms",
        "total_latency_ms",
        "false_alarm",
        "correct_detection",
        "prototype_version",
    ]

    def __init__(self, prototype="ALFA", output_dir="logs", session_label=None,
                 fps_window=30):
        self.prototype = prototype
        os.makedirs(output_dir, exist_ok=True)

        session_label = session_label or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filepath = os.path.join(output_dir, f"log_{prototype}_{session_label}.csv")

        self._file = open(self.filepath, mode="w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDNAMES)
        self._writer.writeheader()

        self._start_time = time.time()
        self._frame_times = []
        self._fps_window = fps_window
        self._frame_number = 0
        self._false_alarms = 0
        self._correct_detections = 0

    def log_frame(self, frame_processing_time_s, face_detected,
                   ear_left, ear_right, ear_avg, ear_threshold, eye_state,
                   classification, consecutive_low_ear_frames, buzzer_active,
                   time_to_alert_ms=None, total_latency_ms=None,
                   false_alarm=False, correct_detection=False,
                   tracking_status="OK", system_state="RUNNING"):

        self._frame_number += 1
        elapsed = time.time() - self._start_time

        fps_instant = 1.0 / frame_processing_time_s if frame_processing_time_s > 0 else 0.0

        self._frame_times.append(frame_processing_time_s)
        if len(self._frame_times) > self._fps_window:
            self._frame_times.pop(0)
        avg_frame_time = sum(self._frame_times) / len(self._frame_times)
        fps_average = 1.0 / avg_frame_time if avg_frame_time > 0 else 0.0

        if false_alarm:
            self._false_alarms += 1
        if correct_detection:
            self._correct_detections += 1

        row = {
            "timestamp": datetime.now().isoformat(timespec="milliseconds"),
            "frame_number": self._frame_number,
            "elapsed_time_s": round(elapsed, 3),
            "frame_processing_time_ms": round(frame_processing_time_s * 1000, 2),
            "fps_instant": round(fps_instant, 2),
            "fps_average": round(fps_average, 2),
            "system_state": system_state,
            "face_detected": int(face_detected),
            "tracking_status": tracking_status,
            "ear_left": round(ear_left, 4) if ear_left is not None else "",
            "ear_right": round(ear_right, 4) if ear_right is not None else "",
            "ear_avg": round(ear_avg, 4) if ear_avg is not None else "",
            "ear_threshold": ear_threshold,
            "eye_state": eye_state,
            "classification": classification,
            "consecutive_low_ear_frames": consecutive_low_ear_frames,
            "buzzer_active": int(buzzer_active),
            "time_to_alert_ms": round(time_to_alert_ms, 2) if time_to_alert_ms is not None else "",
            "total_latency_ms": round(total_latency_ms, 2) if total_latency_ms is not None else "",
            "false_alarm": int(false_alarm),
            "correct_detection": int(correct_detection),
            "prototype_version": self.prototype,
        }

        self._writer.writerow(row)

    def summary(self):
        return {
            "prototype": self.prototype,
            "total_frames": self._frame_number,
            "false_alarms": self._false_alarms,
            "correct_detections": self._correct_detections,
            "elapsed_time_s": round(time.time() - self._start_time, 2),
        }

    def close(self):
        self._file.flush()
        self._file.close()
        return self.filepath