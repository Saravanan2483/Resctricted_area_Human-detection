import cv2
import time
import json
import os
import numpy as np
from ultralytics import YOLO

# ====== Config ======
SOURCE = "rtsp://Robonetics:Robo2025@192.168.1.34:554/Streaming/Channels/901"

MODEL_WEIGHTS = "yolov8n.pt"   # or 'yolov8s.pt' for better accuracy
CONF = 0.5
IOU = 0.45
MIN_BOX_H = 40
ROI_FILE = "roi.json"
WINDOW = "Human detector (Hikvision CCTV + ROI)"
TINT_ALPHA = 0.25
SHOW_HELP = True

# =====================

# Try to use GPU if available
try:
    import torch
    DEVICE = 0 if torch.cuda.is_available() else "cpu"
except Exception:
    DEVICE = "cpu"

# Mouse/ROI state
editing = False
points = []          # temp points while editing
roi_pts = None       # finalized ROI (np.array Nx2, int32)
hover_xy = None      # for drawing a line to the mouse while editing

def save_roi(path, pts):
    try:
        data = {"roi": pts.tolist() if isinstance(pts, np.ndarray) else pts}
        with open(path, "w") as f:
            json.dump(data, f)
        print(f"Saved ROI to {path}")
    except Exception as e:
        print("Save ROI failed:", e)

def load_roi(path):
    global roi_pts
    if not os.path.isfile(path):
        print(f"No ROI file found at {path}")
        return
    try:
        with open(path, "r") as f:
            data = json.load(f)
        arr = np.array(data["roi"], dtype=np.int32)
        if arr.shape[0] >= 3:
            roi_pts = arr
            print(f"Loaded ROI from {path}: {arr.shape[0]} points")
        else:
            print("ROI file has fewer than 3 points.")
    except Exception as e:
        print("Load ROI failed:", e)

def mouse_cb(event, x, y, flags, param):
    global points, hover_xy
    if event == cv2.EVENT_MOUSEMOVE:
        hover_xy = (x, y)
    if not editing:
        return
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
    elif event == cv2.EVENT_RBUTTONDOWN:
        if points:
            points.pop()

def draw_roi_overlay(frame):
    if roi_pts is not None and len(roi_pts) >= 3:
        overlay = frame.copy()
        cv2.fillPoly(overlay, [roi_pts], color=(0, 255, 255))
        cv2.addWeighted(overlay, TINT_ALPHA, frame, 1 - TINT_ALPHA, 0, frame)
        cv2.polylines(frame, [roi_pts], True, (0, 255, 255), 2)
        cv2.putText(frame, "Restricted Area", tuple(roi_pts[0]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

def draw_editing_overlay(frame):
    if not points:
        return
    for i, (px, py) in enumerate(points):
        cv2.circle(frame, (px, py), 4, (0, 255, 255), -1)
        if i > 0:
            cv2.line(frame, points[i - 1], points[i], (0, 255, 255), 2)
    if hover_xy is not None:
        cv2.line(frame, points[-1], hover_xy, (0, 200, 200), 1)

def point_in_roi(roi, pt):
    if roi is None or len(roi) < 3:
        return False
    return cv2.pointPolygonTest(roi, pt, False) >= 0

def draw_help(frame):
    lines = [
        "[h] toggle help",
        "[e] edit ROI  |  left-click add  |  [u] undo  |  [c] clear",
        "[f]/[Enter] finish ROI  |  [s] save ROI  |  [l] load ROI",
        "[q]/[ESC] quit",
    ]
    y = 24
    for line in lines:
        (text_w, text_h), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        x = frame.shape[1] - text_w - 20   # align right with 20px margin
        cv2.putText(frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        y += 24

def main():
    global editing, points, roi_pts, SHOW_HELP

    print("Connecting to Hikvision RTSP…")
    cap = cv2.VideoCapture(SOURCE, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        print("❌ Cannot connect to CCTV stream. Check IP/username/password.")
        return

    # Force resolution (may or may not work depending on stream)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    model = YOLO(MODEL_WEIGHTS)

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, mouse_cb)

    fps_t0 = time.time()
    fps_cnt = 0
    fps_val = 0.0

    print("Controls: e=edit ROI, u=undo, c=clear, f/Enter=finish, s=save, l=load, h=help, q=quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("⚠️ Frame grab failed — stream may have dropped. Retrying…")
            continue

        # Run person detection
        results = model(
            frame,
            conf=CONF,
            iou=IOU,
            classes=[0],     # person
            device=DEVICE,
            verbose=False
        )
        result = results[0]

        # Draw ROI overlays
        draw_roi_overlay(frame)
        if editing:
            draw_editing_overlay(frame)

        # Draw detections and check zone
        someone_in_zone = False
        if result and result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].cpu().numpy()]
                h = y2 - y1
                if h < MIN_BOX_H:
                    continue
                conf = float(box.conf[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                inside = point_in_roi(roi_pts, (cx, cy))

                color = (0, 0, 255) if inside else (0, 200, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"person {conf:.2f}", (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.circle(frame, (cx, cy), 3, color, -1)
                if inside:
                    someone_in_zone = True

        # Status banners
        if someone_in_zone:
            cv2.putText(frame, "🚨 HUMAN IN RESTRICTED AREA 🚨", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

        # FPS counter
        fps_cnt += 1
        now = time.time()
        if now - fps_t0 >= 1.0:
            fps_val = fps_cnt / (now - fps_t0)
            fps_t0 = now
            fps_cnt = 0
        cv2.putText(frame, f"{fps_val:.1f} FPS ({'GPU' if DEVICE != 'cpu' else 'CPU'})",
                    (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        if SHOW_HELP:
            draw_help(frame)

        if editing:
            cv2.putText(frame, "EDIT MODE: click to add points, f/Enter to finish",
                        (20, frame.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

        cv2.imshow(WINDOW, frame)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), 27):  # quit
            break
        elif key == ord('h'):
            SHOW_HELP = not SHOW_HELP
        elif key == ord('e'):
            editing = not editing
            if editing:
                points = []
        elif key == ord('u'):
            if editing and points:
                points.pop()
        elif key == ord('c'):
            if editing:
                points = []
            roi_pts = None
        elif key in (ord('f'), 13):  # finish ROI
            if editing and len(points) >= 3:
                roi_pts = np.array(points, dtype=np.int32)
                editing = False
                print(f"ROI finalized with {len(points)} points.")
            elif editing:
                print("Need at least 3 points to finalize ROI.")
        elif key == ord('s'):
            if roi_pts is not None and len(roi_pts) >= 3:
                save_roi(ROI_FILE, roi_pts)
            elif editing and len(points) >= 3:
                save_roi(ROI_FILE, points)
            else:
                print("No ROI to save (need at least 3 points).")
        elif key == ord('l'):
            load_roi(ROI_FILE)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
