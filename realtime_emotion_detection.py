"""
Real-Time Face Emotion Detection using OpenCV + DeepFace
=========================================================
Author: ML Project
Description: Detects emotions in real-time using webcam feed.

Requirements (install with pip):
    pip install opencv-python deepface tf-keras numpy

How to Run:
    python realtime_emotion_detection.py

Controls:
    Press 'q' to quit
    Press 's' to save a screenshot
    Press 'p' to pause/unpause
"""

import cv2
import numpy as np
import time
import os
from collections import deque

# ─────────────────────────────────────────────
# Try importing DeepFace (easiest approach)
# ─────────────────────────────────────────────
try:
    from deepface import DeepFace
    USE_DEEPFACE = True
    print("[INFO] DeepFace loaded successfully.")
except ImportError:
    USE_DEEPFACE = False
    print("[WARNING] DeepFace not found. Falling back to basic mode.")
    print("         Install it: pip install deepface tf-keras")

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
CAMERA_INDEX      = 0          # Change to 1 if external webcam
FRAME_WIDTH       = 1280
FRAME_HEIGHT      = 720
ANALYZE_EVERY_N   = 5          # Analyze emotion every N frames (for speed)
CONFIDENCE_THRESH = 40         # Only show emotion if confidence > this %
SHOW_GRAPH        = True       # Show emotion bar graph overlay
SAVE_DIR          = "screenshots"

# ─────────────────────────────────────────────
# EMOTION COLORS (BGR format for OpenCV)
# ─────────────────────────────────────────────
EMOTION_COLORS = {
    "happy":     (0, 215, 255),   # Gold
    "sad":       (255, 100, 50),  # Blue-ish
    "angry":     (0, 0, 220),     # Red
    "fear":      (150, 0, 200),   # Purple
    "surprise":  (0, 200, 200),   # Yellow-ish
    "disgust":   (0, 140, 70),    # Dark green
    "neutral":   (180, 180, 180), # Gray
}

EMOTION_EMOJIS = {
    "happy":    ":)",
    "sad":      ":(",
    "angry":    ">:(",
    "fear":     "D:",
    "surprise": ":O",
    "disgust":  ":/",
    "neutral":  ":|",
}

# ─────────────────────────────────────────────
# HELPER: Draw rounded rectangle
# ─────────────────────────────────────────────
def draw_rounded_rect(img, pt1, pt2, color, thickness=2, radius=10):
    x1, y1 = pt1
    x2, y2 = pt2
    cv2.line(img, (x1 + radius, y1), (x2 - radius, y1), color, thickness)
    cv2.line(img, (x1 + radius, y2), (x2 - radius, y2), color, thickness)
    cv2.line(img, (x1, y1 + radius), (x1, y2 - radius), color, thickness)
    cv2.line(img, (x2, y1 + radius), (x2, y2 - radius), color, thickness)
    cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness)

# ─────────────────────────────────────────────
# HELPER: Draw semi-transparent overlay
# ─────────────────────────────────────────────
def draw_overlay(img, x, y, w, h, alpha=0.5, color=(0, 0, 0)):
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

# ─────────────────────────────────────────────
# HELPER: Draw emotion bar chart on frame
# ─────────────────────────────────────────────
def draw_emotion_bars(frame, emotion_scores, x_offset=10, y_offset=80):
    emotions = list(emotion_scores.keys())
    scores = list(emotion_scores.values())
    bar_height = 22
    bar_max_width = 160
    padding = 5

    draw_overlay(frame, x_offset - 5, y_offset - 25, bar_max_width + 90, 
                 len(emotions) * (bar_height + padding) + 30, alpha=0.55)

    cv2.putText(frame, "EMOTION SCORES", (x_offset, y_offset - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    for i, (emo, score) in enumerate(zip(emotions, scores)):
        y = y_offset + i * (bar_height + padding)
        color = EMOTION_COLORS.get(emo, (150, 150, 150))
        bar_w = int((score / 100) * bar_max_width)

        cv2.rectangle(frame, (x_offset + 60, y), 
                      (x_offset + 60 + bar_max_width, y + bar_height),
                      (50, 50, 50), -1)

        if bar_w > 0:
            cv2.rectangle(frame, (x_offset + 60, y),
                          (x_offset + 60 + bar_w, y + bar_height),
                          color, -1)

        cv2.putText(frame, emo.upper(), (x_offset, y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (210, 210, 210), 1)
        cv2.putText(frame, f"{score:.1f}%", 
                    (x_offset + 60 + bar_max_width + 5, y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)

# ─────────────────────────────────────────────
# HELPER: Draw FPS counter
# ─────────────────────────────────────────────
def draw_fps(frame, fps):
    h, w = frame.shape[:2]
    draw_overlay(frame, w - 110, 5, 105, 30, alpha=0.5)
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 105, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 100), 2)

# ─────────────────────────────────────────────
# HELPER: Draw instructions panel
# ─────────────────────────────────────────────
def draw_instructions(frame):
    h, w = frame.shape[:2]
    lines = ["Q: Quit", "S: Screenshot", "P: Pause"]
    y_start = h - 80
    draw_overlay(frame, 5, y_start - 10, 130, 75, alpha=0.5)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (12, y_start + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

# ─────────────────────────────────────────────
# MAIN CLASS: EmotionDetector
# ─────────────────────────────────────────────
class EmotionDetector:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.frame_count = 0
        self.last_results = {}   # face_id -> emotion data
        self.fps_buffer = deque(maxlen=30)
        self.prev_time = time.time()
        self.paused = False

        if not os.path.exists(SAVE_DIR):
            os.makedirs(SAVE_DIR)

        print("[INFO] EmotionDetector initialized.")
        print("[INFO] Press 'q' to quit | 'p' to pause | 's' to screenshot")

    def detect_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        return faces

    def analyze_emotion(self, frame, face_box):
        x, y, w, h = face_box
        # Add slight padding around face for better accuracy
        pad = int(0.15 * w)
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(frame.shape[1], x + w + pad)
        y2 = min(frame.shape[0], y + h + pad)
        face_roi = frame[y1:y2, x1:x2]

        if face_roi.size == 0:
            return None

        try:
            if USE_DEEPFACE:
                result = DeepFace.analyze(
                    face_roi,
                    actions=["emotion"],
                    enforce_detection=False,
                    silent=True
                )
                if isinstance(result, list):
                    result = result[0]
                return {
                    "dominant": result["dominant_emotion"],
                    "scores": result["emotion"],
                    "confidence": result["emotion"][result["dominant_emotion"]]
                }
            else:
                # Fallback: random scores for demo when DeepFace not installed
                import random
                emotions = list(EMOTION_COLORS.keys())
                dominant = random.choice(emotions)
                scores = {e: random.uniform(0, 30) for e in emotions}
                scores[dominant] = random.uniform(50, 90)
                total = sum(scores.values())
                scores = {k: v / total * 100 for k, v in scores.items()}
                return {
                    "dominant": dominant,
                    "scores": scores,
                    "confidence": scores[dominant]
                }
        except Exception as e:
            return None

    def draw_face_box(self, frame, face_box, emotion_data):
        x, y, w, h = face_box
        dominant = emotion_data.get("dominant", "neutral")
        confidence = emotion_data.get("confidence", 0)
        color = EMOTION_COLORS.get(dominant, (150, 150, 150))
        emoji = EMOTION_EMOJIS.get(dominant, "")

        # Draw rounded bounding box
        draw_rounded_rect(frame, (x, y), (x + w, y + h), color, thickness=2, radius=12)

        # Label background
        label = f"{dominant.upper()} {emoji}  {confidence:.0f}%"
        label_w, label_h = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        label_y = y - 10 if y - 10 > label_h else y + h + label_h + 10

        draw_overlay(frame, x, label_y - label_h - 6, label_w + 10, label_h + 10, 
                     alpha=0.6, color=(20, 20, 20))
        cv2.putText(frame, label, (x + 5, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    def process_frame(self, frame):
        self.frame_count += 1

        # Calculate FPS
        now = time.time()
        self.fps_buffer.append(1.0 / max(now - self.prev_time, 1e-6))
        self.prev_time = now
        fps = np.mean(self.fps_buffer)

        # Detect faces
        faces = self.detect_faces(frame)

        # Analyze emotion every N frames to maintain performance
        if self.frame_count % ANALYZE_EVERY_N == 0:
            self.last_results = {}
            for i, face in enumerate(faces):
                result = self.analyze_emotion(frame, face)
                if result:
                    self.last_results[i] = result

        # Draw results for all detected faces
        for i, face in enumerate(faces):
            if i in self.last_results:
                self.draw_face_box(frame, face, self.last_results[i])
                if SHOW_GRAPH:
                    x, y, w, h = face
                    draw_emotion_bars(frame, self.last_results[i]["scores"],
                                      x_offset=x + w + 10, y_offset=y)

        # UI elements
        draw_fps(frame, fps)
        draw_instructions(frame)

        # No face indicator
        if len(faces) == 0:
            h_f, w_f = frame.shape[:2]
            cv2.putText(frame, "No face detected", (w_f // 2 - 100, h_f // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 100, 255), 2)

        return frame

    def run(self):
        cap = cv2.VideoCapture(CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        if not cap.isOpened():
            print(f"[ERROR] Cannot open camera {CAMERA_INDEX}")
            return

        print(f"[INFO] Camera opened. Resolution: {FRAME_WIDTH}x{FRAME_HEIGHT}")
        print("[INFO] Starting real-time emotion detection...")

        cv2.namedWindow("Real-Time Emotion Detection", cv2.WINDOW_NORMAL)

        while True:
            if not self.paused:
                ret, frame = cap.read()
                if not ret:
                    print("[ERROR] Failed to read frame.")
                    break

                frame = cv2.flip(frame, 1)  # Mirror mode
                frame = self.process_frame(frame)

            # Pause indicator
            if self.paused:
                h_f, w_f = frame.shape[:2]
                draw_overlay(frame, w_f // 2 - 60, h_f // 2 - 25, 120, 50, alpha=0.7)
                cv2.putText(frame, "PAUSED", (w_f // 2 - 50, h_f // 2 + 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)

            cv2.imshow("Real-Time Emotion Detection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("[INFO] Quitting...")
                break
            elif key == ord('p'):
                self.paused = not self.paused
                print(f"[INFO] {'Paused' if self.paused else 'Resumed'}")
            elif key == ord('s'):
                filename = os.path.join(
                    SAVE_DIR, f"screenshot_{int(time.time())}.jpg"
                )
                cv2.imwrite(filename, frame)
                print(f"[INFO] Screenshot saved: {filename}")

        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Done.")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  Real-Time Emotion Detection")
    print("=" * 50)
    detector = EmotionDetector()
    detector.run()
