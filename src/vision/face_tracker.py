import cv2
import dlib

class FaceTracker:
    def __init__(self, face_detector, detection_scale=0.5, redetect_interval=5,
                 min_tracking_quality=7.0):
        self.face_detector = face_detector
        self.detection_scale = detection_scale
        self.redetect_interval = redetect_interval
        self.min_tracking_quality = min_tracking_quality

        self._tracker = dlib.correlation_tracker()
        self._tracking = False
        self._frame_count = 0

    def _detect_scaled(self, gray):
        small = cv2.resize(gray, (0, 0), fx=self.detection_scale, fy=self.detection_scale)
        faces_small = self.face_detector.detect(small)
        if len(faces_small) == 0:
            return None

        f = faces_small[0]
        scale = self.detection_scale
        return dlib.rectangle(
            int(f.left() / scale), int(f.top() / scale),
            int(f.right() / scale), int(f.bottom() / scale),
        )

    def update(self, gray):
        self._frame_count += 1

        need_redetect = (not self._tracking) or (self._frame_count % self.redetect_interval == 0)

        if need_redetect:
            rect = self._detect_scaled(gray)
            if rect is not None:
                self._tracker.start_track(gray, rect)
                self._tracking = True
                return rect
            self._tracking = False
            return None

        quality = self._tracker.update(gray)
        if quality < self.min_tracking_quality:
            self._tracking = False
            rect = self._detect_scaled(gray)
            if rect is not None:
                self._tracker.start_track(gray, rect)
                self._tracking = True
            return rect

        pos = self._tracker.get_position()
        return dlib.rectangle(
            int(pos.left()), int(pos.top()),
            int(pos.right()), int(pos.bottom()),
        )