import cv2

from src.pipeline.drowsiness_pipeline import DrowsinessPipeline

def draw_overlay(result):
    frame = result["frame"]

    if result["face_detected"]:
        cv2.polylines(frame, [result["left_eye"]], True, (0, 255, 0), 1)
        cv2.polylines(frame, [result["right_eye"]], True, (0, 255, 0), 1)
        cv2.putText(frame, f"EAR: {result['ear']:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    if result["is_drowsy"]:
        cv2.putText(frame, "Closed Eyes", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    cv2.putText(frame, f"FPS: {result['fps_instant']:.1f}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # "DET" = frame donde corrió el detector HOG completo
    # "trk" = frame barato, reutilizando el último rectángulo facial
    tag = "DET" if result["ran_full_detection"] else "trk"
    cv2.putText(frame, tag, (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    return frame


def main():
    pipeline = DrowsinessPipeline(prototype_label="FASE2_PI_DEBUG")

    try:
        while True:
            result = pipeline.process_next_frame()
            if result is None:
                break

            frame = draw_overlay(result)
            cv2.imshow("Drowsiness Detection - DEBUG", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        path, summary = pipeline.cleanup()
        cv2.destroyAllWindows()
        print(f"Log guardado en: {path}")
        print(summary)


if __name__ == "__main__":
    main()