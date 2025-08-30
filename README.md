# Resctricted_area_Human-detection
# Human Detection with YOLOv8 + Virtual ROI

This project uses **YOLOv8** and **OpenCV** to detect humans from a webcam feed and check whether they enter a **restricted area (ROI)** defined virtually by the user.

The ROI (Region of Interest) can be drawn interactively on the video feed, saved/loaded from a JSON file, and used to trigger warnings if someone enters.

---

## ✨ Features
- Real-time **human detection** using [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics).
- Draw and edit a **virtual restricted zone (ROI)** directly on the video feed.
- Save/load ROI from `roi.json`.
- Highlight detections inside/outside the zone.
- Live **FPS counter** (CPU/GPU).
- Interactive keyboard & mouse controls.

---

## 🖥️ Demo
![WhatsApp Image 2025-08-30 at 10 13 02_55759562](https://github.com/user-attachments/assets/0359c09d-f964-480c-9e42-d937829ddf8e)

- The program opens your **webcam feed**.
- Use your mouse to define a polygonal restricted area.
- Detected people inside the ROI are shown in **red**, others in **green**.
- If someone enters the zone → a warning banner is displayed.

---

## ⚙️ Requirements
Install dependencies:

```bash
pip install opencv-python numpy ultralytics torch
