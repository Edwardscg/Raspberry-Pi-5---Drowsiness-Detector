"""
drowsiness_detector.py (modificado)

Cambios respecto a la versión original:
- Antes el umbral de persistencia era temporal (segundos), lo cual no coincide
  con lo declarado en el informe (20 fotogramas consecutivos, EAR < 0.25).
  Se cambió a un contador de frames consecutivos para que el código sea
  consistente con la metodología documentada en el objetivo específico 2.
- Se agregó el registro del instante exacto en que el EAR cruza el umbral
  (alert_start_time) y el instante en que se dispara la alerta
  (alert_triggered_time), para poder calcular la latencia real
  detección -> alerta que pide el Gráfico 1.
- update() ahora retorna una tupla (is_drowsy, consecutive_frames, latency_ms)
  en lugar de solo un booleano, para poder alimentar el Data Logger.
"""

import time


class DrowsinessDetector:

    def __init__(self, threshold=0.25, consecutive_frames=20):
        self.threshold = threshold
        self.consecutive_frames = consecutive_frames

        self.counter = 0
        self.alert_start_time = None       # momento en que EAR empezó a estar bajo
        self.alert_triggered_time = None   # momento en que se confirmó la alerta

    def update(self, ear):
        is_drowsy = False
        latency_ms = None

        if ear < self.threshold:
            if self.counter == 0:
                self.alert_start_time = time.time()

            self.counter += 1

            if self.counter >= self.consecutive_frames:
                is_drowsy = True
                if self.alert_triggered_time is None:
                    self.alert_triggered_time = time.time()
                    if self.alert_start_time is not None:
                        latency_ms = (self.alert_triggered_time - self.alert_start_time) * 1000
        else:
            self.counter = 0
            self.alert_start_time = None
            self.alert_triggered_time = None

        return is_drowsy, self.counter, latency_ms