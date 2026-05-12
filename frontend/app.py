"""
Flask backend for Sign Language Detection.
Uses keras_model.h5 + labels.txt from E:/major_project_new/training/
Streams annotated webcam frames via MJPEG and exposes JSON APIs.
"""

import os
import time
import math
import threading
import cv2
import numpy as np
import pyttsx3
from collections import deque
from flask import Flask, Response, jsonify, request, render_template

from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier

# ======================== CONFIG ========================
MODEL_PATH = r"E:\major_project_new\training\keras_model.h5"
LABELS_PATH = r"E:\major_project_new\training\labels.txt"

CONFIDENCE_THRESHOLD = 0.75
SMOOTH_BUFFER = 15
IMG_SIZE = 300
OFFSET = 20
FRAME_W, FRAME_H = 640, 480

# ======================== FLASK APP ========================
app = Flask(__name__)

# ======================== LOAD MODEL & LABELS ========================
print("[INFO] Loading model and labels...")
classifier = Classifier(MODEL_PATH, LABELS_PATH)

with open(LABELS_PATH, "r") as f:
    labels = [line.strip().split(" ", 1)[1] if " " in line.strip() else line.strip()
              for line in f.readlines() if line.strip()]
print(f"[INFO] Loaded {len(labels)} labels: {labels}")

# ======================== HAND DETECTOR ========================
detector = HandDetector(maxHands=1)

# ======================== SHARED STATE ========================
state_lock = threading.Lock()
app_state = {
    "prediction": "",
    "confidence": 0.0,
    "text": "",
    "smooth_predictions": deque(maxlen=SMOOTH_BUFFER),
    "last_pred_time": 0,
}

# ======================== TTS ENGINE ========================
tts_lock = threading.Lock()

def speak_text_blocking(text):
    """Run TTS in a separate thread to avoid blocking."""
    try:
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    except Exception as e:
        print(f"[ERROR] TTS failed: {e}")

# ======================== CAMERA ========================
camera_lock = threading.Lock()
cap = None

def get_camera():
    global cap
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap

# ======================== FRAME GENERATOR ========================
def generate_frames():
    """Yield MJPEG frames with hand detection + prediction overlay."""
    while True:
        with camera_lock:
            cam = get_camera()
            success, img = cam.read()

        if not success:
            time.sleep(0.01)
            continue

        img = cv2.resize(img, (FRAME_W, FRAME_H))
        img_output = img.copy()

        hands, img = detector.findHands(img)

        if hands:
            hand = hands[0]
            x, y, w, h = hand['bbox']

            img_white = np.ones((IMG_SIZE, IMG_SIZE, 3), np.uint8) * 255

            # Safe crop
            h_img, w_img, _ = img.shape
            x1 = max(0, x - OFFSET)
            y1 = max(0, y - OFFSET)
            x2 = min(w_img, x + w + OFFSET)
            y2 = min(h_img, y + h + OFFSET)

            img_crop = img[y1:y2, x1:x2]

            if img_crop.size != 0:
                aspect_ratio = h / w

                try:
                    if aspect_ratio > 1:
                        k = IMG_SIZE / h
                        w_cal = math.ceil(k * w)
                        img_resize = cv2.resize(img_crop, (w_cal, IMG_SIZE))
                        w_gap = math.ceil((IMG_SIZE - w_cal) / 2)
                        img_white[:, w_gap:w_cal + w_gap] = img_resize
                    else:
                        k = IMG_SIZE / w
                        h_cal = math.ceil(k * h)
                        img_resize = cv2.resize(img_crop, (IMG_SIZE, h_cal))
                        h_gap = math.ceil((IMG_SIZE - h_cal) / 2)
                        img_white[h_gap:h_cal + h_gap, :] = img_resize
                except Exception as e:
                    print(f"[ERROR] Resize failed: {e}")
                    continue

                # Throttle prediction to avoid overload
                now = time.time()
                with state_lock:
                    should_predict = (now - app_state["last_pred_time"]) > 0.15

                if should_predict:
                    try:
                        prediction, index = classifier.getPrediction(img_white, draw=False)
                        conf = float(max(prediction))

                        with state_lock:
                            app_state["confidence"] = conf
                            app_state["last_pred_time"] = now

                            if conf > CONFIDENCE_THRESHOLD:
                                if 0 <= index < len(labels):
                                    app_state["smooth_predictions"].append(labels[index])
                                else:
                                    print(f"[WARN] Index {index} out of range for {len(labels)} labels.")

                            if app_state["smooth_predictions"]:
                                app_state["prediction"] = max(
                                    set(app_state["smooth_predictions"]),
                                    key=app_state["smooth_predictions"].count
                                )
                    except Exception as e:
                        print(f"[ERROR] Prediction failed: {e}")

                # Draw overlay
                with state_lock:
                    pred = app_state["prediction"]
                    conf = app_state["confidence"]

                if pred:
                    cv2.rectangle(img_output, (x1, y1 - 45), (x1 + 220, y1),
                                  (58, 134, 255), cv2.FILLED)
                    cv2.putText(img_output,
                                f"{pred} ({conf:.0%})",
                                (x1 + 8, y1 - 12),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1.0, (255, 255, 255), 2)
                    cv2.rectangle(img_output, (x1, y1), (x2, y2), (58, 134, 255), 3)
                else:
                    cv2.rectangle(img_output, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Encode and yield
        _, buffer = cv2.imencode('.jpg', img_output, [cv2.IMWRITE_JPEG_QUALITY, 85])
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# ======================== ROUTES ========================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/status')
def api_status():
    with state_lock:
        return jsonify({
            "prediction": app_state["prediction"],
            "confidence": round(app_state["confidence"], 3),
            "text": app_state["text"],
        })

@app.route('/api/add_letter', methods=['POST'])
def api_add_letter():
    with state_lock:
        if app_state["prediction"]:
            app_state["text"] += app_state["prediction"]
        return jsonify({"text": app_state["text"]})

@app.route('/api/space', methods=['POST'])
def api_space():
    with state_lock:
        app_state["text"] += " "
        return jsonify({"text": app_state["text"]})

@app.route('/api/backspace', methods=['POST'])
def api_backspace():
    with state_lock:
        app_state["text"] = app_state["text"][:-1]
        return jsonify({"text": app_state["text"]})

@app.route('/api/clear', methods=['POST'])
def api_clear():
    with state_lock:
        app_state["text"] = ""
        app_state["smooth_predictions"].clear()
        app_state["prediction"] = ""
        app_state["confidence"] = 0.0
        return jsonify({"text": ""})

@app.route('/api/speak', methods=['POST'])
def api_speak():
    with state_lock:
        text = app_state["text"]
    if text.strip():
        t = threading.Thread(target=speak_text_blocking, args=(text,), daemon=True)
        t.start()
        return jsonify({"status": "speaking", "text": text})
    return jsonify({"status": "empty"}), 400

# ======================== MAIN ========================
if __name__ == '__main__':
    print("[INFO] Starting Sign Language Detection server...")
    print("[INFO] Open http://localhost:5000 in your browser")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
