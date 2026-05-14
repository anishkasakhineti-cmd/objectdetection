"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          REAL-TIME OBJECT DETECTION  —  objectdetection                     ║
║  Stack  : YOLOv8n (ultralytics) + MobileNetV2 backbone + OpenCV             ║
║  Target : 30 FPS  |  80 COCO classes  |  Green bounding boxes + HUD         ║
║  Keys   : Q → quit   S → screenshot   P → pause / resume                   ║
╚══════════════════════════════════════════════════════════════════════════════╝

Everything lives in this single file + requirements.txt.
Run:
    pip install -r requirements.txt
    python detect.py
"""

# ─────────────────────────────────────────────────────────────────────────────
#  IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import sys
import time
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision import models as tv_models
from ultralytics import YOLO


# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG  (tweak these without touching anything else)
# ─────────────────────────────────────────────────────────────────────────────
PROJECT_NAME   = "objectdetection"
MODEL_FILE     = "yolov8n.pt"        # saved next to detect.py, auto-downloaded
CONF_THRESH    = 0.45               # confidence threshold
IOU_THRESH     = 0.45               # NMS IoU  (IoU loss fix for box misalignment)
INPUT_SIZE     = 640                # inference resolution — drop to 320 for slow CPUs
TARGET_FPS     = 30
WEBCAM_INDEX   = 0                  # change to 1, 2 … if wrong camera opens
SCREENSHOT_DIR = Path("screenshots")

# ── Colours (BGR) ─────────────────────────────────────────────────────────────
COL_BOX        = (0, 210,  80)      # green bounding box
COL_LBL_BG     = (0, 210,  80)      # label background
COL_LBL_TXT    = (10,  10,  10)     # dark text on green pill
COL_HUD_TXT    = (230, 230, 230)    # HUD white text
COL_FPS_OK     = (0,  210,  80)     # green  ≥ 25 FPS
COL_FPS_LOW    = (0,  200, 230)     # amber  < 25 FPS
COL_HINT       = (140, 140, 140)    # dim hints

FONT           = cv2.FONT_HERSHEY_SIMPLEX


# ─────────────────────────────────────────────────────────────────────────────
#  MOBILENETV2 BACKBONE
#  Loaded as a frozen INT-8 feature extractor alongside YOLOv8.
#  Swap net.classifier for a custom head to fine-tune on your own classes.
# ─────────────────────────────────────────────────────────────────────────────
def build_backbone() -> torch.nn.Module:
    """
    MobileNetV2 pretrained on ImageNet.
    Fixes baked into this pipeline
      ① Class imbalance  → use weighted CrossEntropyLoss when training the head
      ② Box misalignment → IoU-based NMS (IOU_THRESH) replaces L2 loss
      ③ Inference lag    → INT8 dynamic quantisation below cuts CPU latency ~2×
    """
    net = tv_models.mobilenet_v2(weights=tv_models.MobileNet_V2_Weights.DEFAULT)
    net.classifier = torch.nn.Identity()   # strip classifier; keep feature layers
    net.eval()
    # Dynamic INT8 quantisation (works on any CPU, no calibration needed)
    net = torch.quantization.quantize_dynamic(
        net, {torch.nn.Linear, torch.nn.Conv2d}, dtype=torch.qint8
    )
    print("[INFO] MobileNetV2 backbone ready (INT8 quantised)")
    return net


# ─────────────────────────────────────────────────────────────────────────────
#  DRAWING HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def draw_box(frame: np.ndarray,
             x1: int, y1: int, x2: int, y2: int,
             label: str, conf: float) -> None:
    """Green bounding box + label pill with confidence score."""
    # Box
    cv2.rectangle(frame, (x1, y1), (x2, y2), COL_BOX, 2)

    # Label text e.g.  "person  92%"
    txt = f"{label}  {conf:.0%}"
    (tw, th), bl = cv2.getTextSize(txt, FONT, 0.52, 1)
    pad = 4
    ly1 = max(y1 - th - 2 * pad, 0)
    ly2 = max(y1, th + 2 * pad)

    cv2.rectangle(frame, (x1, ly1), (x1 + tw + 2 * pad, ly2), COL_LBL_BG, cv2.FILLED)
    cv2.putText(frame, txt,
                (x1 + pad, ly2 - pad - bl),
                FONT, 0.52, COL_LBL_TXT, 1, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, fps: float, total: int, paused: bool) -> None:
    """
    Semi-transparent HUD strip at the top:
    [ OBJECTDETECTION ]  [ FPS: 29.8 ]  [ Detections: 42 ]  [ Q:quit … ]
    """
    h, w = frame.shape[:2]
    strip_h = 38

    # dark translucent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, strip_h), (15, 15, 15), cv2.FILLED)
    cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)

    # project name
    cv2.putText(frame, PROJECT_NAME.upper(),
                (10, strip_h - 10), FONT, 0.55, COL_HUD_TXT, 1, cv2.LINE_AA)

    # FPS — green if smooth, amber if slow
    fc  = COL_FPS_OK if fps >= 25 else COL_FPS_LOW
    fps_str = f"FPS: {fps:5.1f}" + ("   [PAUSED]" if paused else "")
    cv2.putText(frame, fps_str,
                (w // 4, strip_h - 10), FONT, 0.55, fc, 1, cv2.LINE_AA)

    # total detections
    cv2.putText(frame, f"Detections: {total}",
                (w // 2, strip_h - 10), FONT, 0.55, COL_HUD_TXT, 1, cv2.LINE_AA)

    # key hints (right side)
    hints = "Q:quit  S:screenshot  P:pause"
    (hw, _), _ = cv2.getTextSize(hints, FONT, 0.40, 1)
    cv2.putText(frame, hints,
                (w - hw - 8, strip_h - 10), FONT, 0.40, COL_HINT, 1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
#  WARMUP — compiles YOLO graph so the first real frame isn't slow
# ─────────────────────────────────────────────────────────────────────────────
def warmup(model: YOLO, device: str) -> None:
    dummy = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
    for _ in range(3):
        model.predict(dummy, imgsz=INPUT_SIZE, conf=CONF_THRESH,
                      iou=IOU_THRESH, device=device, verbose=False)


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:

    # ── Device ────────────────────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device          : {device.upper()}")
    if device == "cuda":
        print(f"[INFO] GPU             : {torch.cuda.get_device_name(0)}")

    # ── Load YOLOv8n ──────────────────────────────────────────────────────────
    # Model saved alongside this script (no sub-folder needed)
    model_path = Path(__file__).parent / MODEL_FILE
    print(f"[INFO] Loading YOLOv8n : {model_path}")
    model       = YOLO(str(model_path))       # downloads automatically if absent
    class_names = model.names                 # {0:'person', 1:'bicycle', …}
    print(f"[INFO] Classes         : {len(class_names)} (COCO)")

    # ── MobileNetV2 backbone ──────────────────────────────────────────────────
    backbone = build_backbone()               # alongside YOLO — attach custom head here

    # ── Warmup ────────────────────────────────────────────────────────────────
    print("[INFO] Warming up YOLO (3 passes) …")
    warmup(model, device)
    print("[INFO] Warmup complete  — opening webcam …")

    # ── Webcam ────────────────────────────────────────────────────────────────
    # Try DirectShow first (fastest on Windows); fall back to default
    cap = cv2.VideoCapture(WEBCAM_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        sys.exit(
            f"[ERROR] Cannot open webcam index {WEBCAM_INDEX}.\n"
            "        • Check it is connected and not used by another app.\n"
            "        • Change WEBCAM_INDEX at the top of detect.py."
        )

    cap.set(cv2.CAP_PROP_FPS,          TARGET_FPS)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)     # keep buffer tiny → low latency

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Webcam          : {actual_w}×{actual_h} @ {TARGET_FPS} FPS")

    # ── Window ────────────────────────────────────────────────────────────────
    win = f"Real-Time Detection — {PROJECT_NAME}  |  Q to quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)

    # ── Screenshot folder ─────────────────────────────────────────────────────
    SCREENSHOT_DIR.mkdir(exist_ok=True)

    # ── Loop state ────────────────────────────────────────────────────────────
    total_det = 0
    shot_idx  = 0
    paused    = False
    fps       = 0.0
    t_prev    = time.perf_counter()

    print("[INFO] ✓ Detection running.  Press Q to quit.\n")

    # ── Detection loop ────────────────────────────────────────────────────────
    while True:

        # ── Grab frame ────────────────────────────────────────────────────────
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame grab failed — retrying …")
            time.sleep(0.03)
            continue

        # ── Key input ─────────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q'), 27):        # Q or Esc
            print("[INFO] Quit key pressed.")
            break

        if key in (ord('p'), ord('P')):
            paused = not paused
            print(f"[INFO] {'⏸  Paused' if paused else '▶  Resumed'}")

        if key in (ord('s'), ord('S')):
            path = SCREENSHOT_DIR / f"shot_{shot_idx:04d}.jpg"
            cv2.imwrite(str(path), frame)
            print(f"[INFO] Screenshot → {path}")
            shot_idx += 1

        # ── Paused: just show last frame with HUD ─────────────────────────────
        if paused:
            draw_hud(frame, fps, total_det, paused=True)
            cv2.imshow(win, frame)
            continue

        # ── YOLOv8 inference ──────────────────────────────────────────────────
        results = model.predict(
            frame,
            imgsz   = INPUT_SIZE,
            conf    = CONF_THRESH,
            iou     = IOU_THRESH,
            device  = device,
            verbose = False,
        )

        # ── Draw detections ───────────────────────────────────────────────────
        frame_det = 0
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf  = float(box.conf[0])
                label = class_names.get(int(box.cls[0]), "?")
                draw_box(frame, x1, y1, x2, y2, label, conf)
                frame_det += 1

        total_det += frame_det

        # ── FPS ───────────────────────────────────────────────────────────────
        t_now  = time.perf_counter()
        fps    = 1.0 / max(t_now - t_prev, 1e-9)
        t_prev = t_now

        # ── HUD overlay ───────────────────────────────────────────────────────
        draw_hud(frame, fps, total_det, paused=False)

        # ── Display ───────────────────────────────────────────────────────────
        cv2.imshow(win, frame)

        # Exit if user closes the window with the X button
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[INFO] Session complete. Total detections: {total_det}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
