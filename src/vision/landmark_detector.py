import dlib

class LandmarkDetector:
    def __init__(self, model_path):
        self.predictor = dlib.shape_predictor(model_path)

    def get_landmarks(self, gray, face):
        return self.predictor(gray, face)
