#!/usr/bin/env python3
"""
ENGR 408 — People Counter Prototype
====================================
Uses your webcam + YOLOv8 to detect people in real time,
tracks them with a centroid tracker, and keeps a running
count of unique individuals who have entered the frame.

Click the red STOP button (or press Q) to end the recording
and open a web dashboard with session analytics.

Controls:
    Click STOP button — end recording → open dashboard
    q / ESC           — same as above
    r                 — reset counter
"""

import cv2
import json
import mediapipe as mp
import os
import time
import webbrowser
import numpy as np
from datetime import datetime
from ultralytics import YOLO
from tracker import CentroidTracker

# New mediapipe tasks API aliases
BaseOptions = mp.tasks.BaseOptions
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
VisionRunningMode = mp.tasks.vision.RunningMode


# ── Configuration ──────────────────────────────────────────────────
YOLO_MODEL = "yolov8s.pt"  # small model — accurate
CONFIDENCE_THRESHOLD = 0.50
PERSON_CLASS_ID = 0
CAMERA_INDEX = 0
MAX_DISAPPEARED_FRAMES = 70
MAX_CENTROID_DISTANCE = 180
MIN_IOU = 0.15
MIN_HITS_TO_CONFIRM = 8

# Proximity filter — only count people whose bounding box height is
# at least this fraction of the frame height.  Increase = stricter.
# 0.30 ≈ 5-6 ft, 0.40 ≈ 3-4 ft, 0.50 ≈ 2-3 ft.
# Tune this if background people still sneak in or close people get missed.
MIN_BOX_HEIGHT_RATIO = 0.45

# Eye contact — require frontal face detected for this many frames
MIN_EYE_CONTACT_HITS = 5
FACE_DETECTION_CONFIDENCE = 0.45


# UI colours (BGR)
COLOR_BOX = (0, 255, 0)
COLOR_BOX_FAR = (100, 100, 100)  # grey for filtered-out people
COLOR_BOX_NO_EYE = (0, 140, 255)  # orange — close but no eye contact
COLOR_EYE_BADGE = (0, 220, 0)  # green badge for eye contact
COLOR_ID = (0, 200, 255)
COLOR_PANEL = (40, 40, 40)
COLOR_TEXT = (255, 255, 255)
COLOR_ACCENT = (0, 220, 120)
COLOR_BTN = (0, 0, 200)
COLOR_BTN_HOVER = (0, 0, 255)
COLOR_BTN_TEXT = (255, 255, 255)

# Stop button region (top-right)
BTN_W, BTN_H = 160, 45
BTN_MARGIN = 15

# ── Global state for mouse callback ───────────────────────────────
stop_clicked = False
mouse_pos = (0, 0)


def on_mouse(event, x, y, flags, param):
    """Handle mouse events on the OpenCV window."""
    global stop_clicked, mouse_pos
    mouse_pos = (x, y)
    if event == cv2.EVENT_LBUTTONDOWN:
        frame_w = param["frame_w"]
        bx1 = frame_w - BTN_W - BTN_MARGIN
        by1 = BTN_MARGIN
        bx2 = frame_w - BTN_MARGIN
        by2 = BTN_MARGIN + BTN_H
        if bx1 <= x <= bx2 and by1 <= y <= by2:
            stop_clicked = True


def draw_stop_button(frame):
    """Draw a clickable STOP RECORDING button, with hover highlight."""
    h, w = frame.shape[:2]
    bx1 = w - BTN_W - BTN_MARGIN
    by1 = BTN_MARGIN
    bx2 = w - BTN_MARGIN
    by2 = BTN_MARGIN + BTN_H

    # Hover detection
    hovering = bx1 <= mouse_pos[0] <= bx2 and by1 <= mouse_pos[1] <= by2
    color = COLOR_BTN_HOVER if hovering else COLOR_BTN

    # Button background
    overlay = frame.copy()
    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), color, -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 255, 255), 2)

    # Button text
    text = "STOP"
    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
    tx = bx1 + (BTN_W - text_size[0]) // 2
    ty = by1 + (BTN_H + text_size[1]) // 2
    cv2.putText(frame, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_BTN_TEXT, 2)


def draw_hud(frame, current_in_frame, total_unique, fps):
    """Draw a heads-up-display panel on the frame."""
    h, w = frame.shape[:2]
    panel_h = 110
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_h), COLOR_PANEL, -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Title
    cv2.putText(
        frame,
        "ENGR 408  |  People Counter",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        COLOR_ACCENT,
        2,
    )

    # Stats
    cv2.putText(
        frame,
        f"In Frame Now:  {current_in_frame}",
        (15, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        COLOR_TEXT,
        1,
    )
    cv2.putText(
        frame,
        f"Total Unique:  {total_unique}",
        (15, 88),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        COLOR_TEXT,
        1,
    )

    # Real clock time + FPS (right side, below button)
    now_str = datetime.now().strftime("%I:%M:%S %p")
    cv2.putText(
        frame, now_str, (w - 170, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 1
    )
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (w - 130, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (180, 180, 180),
        1,
    )

    # Recording indicator (pulsing red dot)
    if int(time.time() * 2) % 2 == 0:
        cv2.circle(frame, (w - 185, 75), 6, (0, 0, 255), -1)

    # Bottom bar
    cv2.putText(
        frame,
        "[R] Reset Counter",
        (15, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (180, 180, 180),
        1,
    )


def save_session_and_open_dashboard(session_data):
    """Generate a self-contained HTML dashboard with embedded data."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    template_path = os.path.join(script_dir, "dashboard_template.html")
    output_path = os.path.join(script_dir, "dashboard.html")

    with open(template_path, "r") as f:
        template = f.read()

    # Inject session data directly into the HTML as a JS variable
    data_json = json.dumps(session_data, indent=2)
    html = template.replace(
        "/*__SESSION_DATA__*/",
        f"const SESSION_DATA = {data_json};",
    )

    with open(output_path, "w") as f:
        f.write(html)

    print(f"Dashboard saved to {output_path}")
    print("Opening in browser...")
    webbrowser.open(f"file://{output_path}")


def main():
    global stop_clicked

    # ── Load models ────────────────────────────────────────────────
    print("Loading YOLOv8 model...")
    model = YOLO(YOLO_MODEL)
    print("Model loaded.")

    print("Loading face detector...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    face_model_path = os.path.join(script_dir, "blaze_face_short_range.tflite")
    face_options = FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=face_model_path),
        running_mode=VisionRunningMode.VIDEO,
        min_detection_confidence=FACE_DETECTION_CONFIDENCE,
    )
    face_detector = FaceDetector.create_from_options(face_options)
    print("Face detector loaded.")

    # ── Open camera ────────────────────────────────────────────────
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("ERROR: Cannot open camera. Check your webcam connection.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Get actual frame dimensions
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # ── Window + mouse callback ────────────────────────────────────
    win_name = "ENGR 408 — People Counter"
    cv2.namedWindow(win_name)
    cv2.setMouseCallback(win_name, on_mouse, {"frame_w": frame_w})

    tracker = CentroidTracker(
        max_disappeared=MAX_DISAPPEARED_FRAMES,
        max_distance=MAX_CENTROID_DISTANCE,
        min_iou=MIN_IOU,
        min_hits=MIN_HITS_TO_CONFIRM,
        min_eye_contact_hits=MIN_EYE_CONTACT_HITS,
    )

    fps = 0.0
    prev_time = time.time()
    start_time = time.time()

    # ── Time-series data collection ────────────────────────────────
    timeline = []  # [{t, in_frame, total, est_wait}]
    last_sample = 0.0  # sample once per second
    peak_in_frame = 0
    current_in_frame = 0
    prev_total_count = 0  # for computing throughput between samples

    print("Camera started. Click STOP or press Q to finish and open dashboard.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame — exiting.")
            break

        elapsed = time.time() - start_time

        # ── Detect people ──────────────────────────────────────────
        results = model(frame, verbose=False, conf=CONFIDENCE_THRESHOLD)
        detections = results[0]
        min_box_h = int(frame_h * MIN_BOX_HEIGHT_RATIO)

        rects = []
        far_rects = []
        for box in detections.boxes:
            cls_id = int(box.cls[0])
            if cls_id != PERSON_CLASS_ID:
                continue
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            box_h = y2 - y1
            if box_h >= min_box_h:
                rects.append((x1, y1, x2, y2))  # close enough
            else:
                far_rects.append((x1, y1, x2, y2))  # too far — skip

        # ── Update tracker ─────────────────────────────────────────
        objects = tracker.update(rects)

        # ── Detect frontal faces (eye contact) ─────────────────────
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int((time.time() - start_time) * 1000)
        face_results = face_detector.detect_for_video(mp_image, timestamp_ms)
        face_boxes = []
        for det in face_results.detections:
            bb = det.bounding_box
            fx1 = bb.origin_x
            fy1 = bb.origin_y
            fx2 = bb.origin_x + bb.width
            fy2 = bb.origin_y + bb.height
            face_boxes.append((fx1, fy1, fx2, fy2))

        tracker.update_eye_contact(face_boxes)

        current_in_frame = len(objects)
        peak_in_frame = max(peak_in_frame, current_in_frame)

        # ── Sample data + wait time estimate (once per second) ─────
        if elapsed - last_sample >= 1.0:
            # Throughput: people confirmed since last sample
            delta_people = tracker.total_count - prev_total_count
            prev_total_count = tracker.total_count

            # Rolling throughput: use all timeline data from last 30s
            # to get a stable people-per-minute rate
            lookback = [
                p
                for p in timeline
                if len(timeline) == 0 or timeline[-1]["_elapsed"] - p["_elapsed"] < 30
            ]
            if len(lookback) >= 2 and elapsed > 5:
                window_people = tracker.total_count - lookback[0].get("_total_snap", 0)
                window_secs = elapsed - lookback[0]["_elapsed"]
                throughput_pm = (window_people / max(window_secs, 1)) * 60  # per min
            else:
                throughput_pm = 0.0

            # Little's Law: wait = queue_length / throughput_rate
            if throughput_pm > 0:
                est_wait = (current_in_frame / throughput_pm) * 60  # seconds
            else:
                est_wait = 0.0

            timeline.append(
                {
                    "t": datetime.now().strftime("%I:%M:%S %p"),
                    "in_frame": current_in_frame,
                    "total": tracker.total_count,
                    "est_wait": round(est_wait, 1),
                    "throughput_pm": round(throughput_pm, 2),
                    "_elapsed": elapsed,  # internal, stripped later
                    "_total_snap": tracker.total_count,  # internal
                }
            )
            last_sample = elapsed

        # ── Draw far people in grey (filtered out) ─────────────────
        for x1, y1, x2, y2 in far_rects:
            cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_BOX_FAR, 1)
            cv2.putText(
                frame,
                "too far",
                (x1, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                COLOR_BOX_FAR,
                1,
            )

        # ── Draw tracked people ────────────────────────────────────
        for track_id, track in tracker.all_tracks.items():
            cx, cy = track.centroid.astype(int)
            x1, y1, x2, y2 = track.bbox

            if track.confirmed:
                cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_BOX, 2)
                cv2.putText(
                    frame,
                    f"ID {track.id}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    COLOR_ID,
                    2,
                )
                if track.has_eye_contact:
                    cv2.circle(frame, (x2 - 12, y1 + 12), 8, COLOR_EYE_BADGE, -1)
                    cv2.putText(
                        frame,
                        "E",
                        (x2 - 17, y1 + 16),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.35,
                        (0, 0, 0),
                        1,
                    )
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_BOX_NO_EYE, 1)
                status = "looking..." if track.has_eye_contact else "no eye contact"
                cv2.putText(
                    frame,
                    status,
                    (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    COLOR_BOX_NO_EYE,
                    1,
                )

            cv2.circle(frame, (cx, cy), 4, COLOR_ID, -1)

        # ── FPS ────────────────────────────────────────────────────
        current_time = time.time()
        fps = 0.9 * fps + 0.1 / max(current_time - prev_time, 1e-6)
        prev_time = current_time

        # ── Draw UI ────────────────────────────────────────────────
        draw_hud(frame, current_in_frame, tracker.total_count, fps)
        draw_stop_button(frame)

        cv2.imshow(win_name, frame)

        # ── Controls ───────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or stop_clicked:
            break
        elif key == ord("r"):
            tracker = CentroidTracker(
                max_disappeared=MAX_DISAPPEARED_FRAMES,
                max_distance=MAX_CENTROID_DISTANCE,
                min_iou=MIN_IOU,
                min_hits=MIN_HITS_TO_CONFIRM,
                min_eye_contact_hits=MIN_EYE_CONTACT_HITS,
            )
            timeline.clear()
            peak_in_frame = 0
            start_time = time.time()
            last_sample = 0.0
            print("Counter reset.")

    # ── Cleanup ─────────────────────────────────────────────────────
    cap.release()
    face_detector.close()
    cv2.destroyAllWindows()

    # ── Final data sample ──────────────────────────────────────────
    elapsed = time.time() - start_time
    timeline.append(
        {
            "t": datetime.now().strftime("%I:%M:%S %p"),
            "in_frame": current_in_frame,
            "total": tracker.total_count,
            "est_wait": 0.0,
            "throughput_pm": 0.0,
            "_elapsed": elapsed,
            "_total_snap": tracker.total_count,
        }
    )

    # ── Compute summary wait-time stats ────────────────────────────
    wait_values = [p["est_wait"] for p in timeline if p["est_wait"] > 0]
    avg_wait = round(sum(wait_values) / len(wait_values), 1) if wait_values else 0.0
    peak_wait = round(max(wait_values), 1) if wait_values else 0.0

    throughput_values = [p["throughput_pm"] for p in timeline if p["throughput_pm"] > 0]
    avg_throughput = (
        round(sum(throughput_values) / len(throughput_values), 1)
        if throughput_values
        else 0.0
    )

    # Strip internal keys before saving
    clean_timeline = [
        {k: v for k, v in p.items() if not k.startswith("_")} for p in timeline
    ]

    session_data = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "duration_sec": round(elapsed, 1),
        "total_unique": tracker.total_count,
        "peak_in_frame": peak_in_frame,
        "avg_fps": round(fps, 1),
        "avg_wait_sec": avg_wait,
        "peak_wait_sec": peak_wait,
        "avg_throughput_pm": avg_throughput,
        "timeline": clean_timeline,
    }

    print(f"\nSession ended. Total unique people: {tracker.total_count}")
    save_session_and_open_dashboard(session_data)


if __name__ == "__main__":
    main()
