import json
import sys
import time
from collections import Counter

import cv2
from ultralytics import YOLO

MODEL = "yolo11n.pt"  # downloaded automatically on first run


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "sample/input.mp4"
    dst = sys.argv[2] if len(sys.argv) > 2 else "sample/output.mp4"

    model = YOLO(MODEL)
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frames, detections, max_per_frame = 0, Counter(), Counter()
    start = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = model(frame, conf=0.4, verbose=False)[0]
        names = [model.names[int(c)] for c in result.boxes.cls]
        detections.update(names)
        for name, n in Counter(names).items():
            max_per_frame[name] = max(max_per_frame[name], n)
        out.write(result.plot())  # frame with boxes and labels drawn
        frames += 1
    elapsed = time.time() - start
    cap.release()
    out.release()

    summary = {
        "model": MODEL,
        "frames": frames,
        "seconds": round(elapsed, 2),
        "fps_processed": round(frames / elapsed, 1),
        "detections_total": dict(detections),
        "max_objects_in_one_frame": dict(max_per_frame),
    }
    print(json.dumps(summary, indent=2))
    with open(dst.rsplit(".", 1)[0] + ".json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved -> {dst}")


if __name__ == "__main__":
    main()
