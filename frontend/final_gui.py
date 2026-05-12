import sys
import cv2
import numpy as np
import math
import time
import pyttsx3
import tensorflow as tf

from collections import deque
from PyQt5.QtWidgets import *
from PyQt5.QtGui import *
from PyQt5.QtCore import *

from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier

# ================= CONFIG =================
CONFIDENCE_THRESHOLD = 0.75
SMOOTH_BUFFER = 15
IMG_SIZE = 300
OFFSET = 20

# ================= VOICE =================
engine = pyttsx3.init()

def speak(text):
    engine.say(text)
    engine.runAndWait()

def make_gradcam_heatmap(img_array, model, last_conv_layer_name="Conv_1", pred_index=None):
    try:
        seq1 = model.get_layer('sequential_1')
        model1 = seq1.get_layer('model1')
        pool_layer = seq1.get_layer('global_average_pooling2d_GlobalAveragePooling2D1')
        seq3 = model.get_layer('sequential_3')
        
        grad_model1 = tf.keras.models.Model(
            model1.inputs, [model1.get_layer(last_conv_layer_name).output, model1.output]
        )
        
        with tf.GradientTape() as tape:
            conv_output, model1_output = grad_model1(img_array)
            tape.watch(conv_output)
            x = pool_layer(model1_output)
            preds = seq3(x)
            
            if pred_index is None:
                pred_index = tf.argmax(preds[0])
            class_channel = preds[:, pred_index]
            
        grads = tape.gradient(class_channel, conv_output)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_output = conv_output[0]
        heatmap = conv_output @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        return heatmap.numpy()
    except Exception as e:
        print("Grad-CAM error:", e)
        return None

# ================= MAIN APP =================
class SignApp(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("AI Sign Language System")
        self.setGeometry(100, 100, 1000, 600)

        # Camera
        self.cap = cv2.VideoCapture(0)

        # Models
        self.detector = HandDetector(maxHands=1)
        self.classifier = Classifier(r"E:\major_project_new\training\keras_model.h5", r"E:\major_project_new\training\labels.txt")

        # ✅ FIX 2: Load labels from labels.txt instead of hardcoding A-Z
        try:
            with open(r"E:\major_project_new\training\labels.txt", "r") as f:
                self.labels = [line.strip() for line in f.readlines()]
            print(f"[INFO] Loaded {len(self.labels)} labels: {self.labels}")
        except FileNotFoundError:
            print("[WARNING] labels.txt not found. Falling back to A-Z.")
            self.labels = [chr(i) for i in range(65, 91)]

        # Prediction smoothing
        self.smooth_predictions = deque(maxlen=SMOOTH_BUFFER)
        self.final_prediction = ""
        self.confidence = 0.0

        # Text output
        self.text_output = ""
        self.last_added_time = 0
        self.last_pred_time = 0

        # ================= UI =================
        self.image_label = QLabel(self)
        self.image_label.setFixedSize(640, 480)

        self.pred_label = QLabel("Prediction: --")
        self.pred_label.setFont(QFont("Arial", 13, QFont.Bold))
        self.pred_label.setAlignment(Qt.AlignCenter)

        self.conf_label = QLabel("Confidence: --")
        self.conf_label.setFont(QFont("Arial", 11))
        self.conf_label.setAlignment(Qt.AlignCenter)

        self.text_box = QTextEdit(self)
        self.text_box.setPlaceholderText("Recognized text will appear here...")
        self.text_box.setFont(QFont("Arial", 14))

        # Buttons
        self.btn_add   = QPushButton("Add Letter (Space)")
        self.btn_back  = QPushButton("Backspace (←)")
        self.btn_clear = QPushButton("Clear (C)")
        self.btn_save  = QPushButton("Save (S)")
        self.btn_speak = QPushButton("Speak")

        # Style buttons
        btn_style = """
            QPushButton {
                background-color: #2c2c2c;
                color: white;
                border: 1px solid #555;
                border-radius: 6px;
                padding: 8px;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: #3a86ff;
            }
            QPushButton:pressed {
                background-color: #1a56cc;
            }
        """
        for btn in [self.btn_add, self.btn_back, self.btn_clear,
                    self.btn_save, self.btn_speak]:
            btn.setStyleSheet(btn_style)

        self.heatmap_label = QLabel(self)
        self.heatmap_label.setFixedSize(IMG_SIZE, IMG_SIZE)
        self.heatmap_label.setAlignment(Qt.AlignCenter)
        self.heatmap_label.setText("Heatmap")
        self.heatmap_label.setStyleSheet("border: 1px solid #555; background-color: #2c2c2c;")

        # Layout
        right_layout = QVBoxLayout()
        right_layout.addWidget(self.pred_label)
        right_layout.addWidget(self.conf_label)
        right_layout.addWidget(self.text_box)
        right_layout.addWidget(self.btn_add)
        right_layout.addWidget(self.btn_back)
        right_layout.addWidget(self.btn_clear)
        right_layout.addWidget(self.btn_save)
        right_layout.addWidget(self.btn_speak)
        right_layout.addWidget(self.heatmap_label)

        main_layout = QHBoxLayout()
        main_layout.addWidget(self.image_label)
        main_layout.addLayout(right_layout)

        self.setLayout(main_layout)

        # ================= BUTTON EVENTS =================
        self.btn_add.clicked.connect(self.add_letter)
        self.btn_clear.clicked.connect(self.clear_text)
        self.btn_back.clicked.connect(self.backspace)
        self.btn_save.clicked.connect(self.save_text)
        self.btn_speak.clicked.connect(self.speak_text)

        # Timer
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    # ================= KEYBOARD SUPPORT =================
    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Space:
            self.add_letter()
        elif event.key() == Qt.Key_C:
            self.clear_text()
        elif event.key() == Qt.Key_Backspace:
            self.backspace()
        elif event.key() == Qt.Key_S:
            self.save_text()

    # ================= FRAME UPDATE =================
    def update_frame(self):
        success, img = self.cap.read()
        if not success:
            return

        img = cv2.resize(img, (640, 480))
        imgOutput = img.copy()

        hands, img = self.detector.findHands(img)

        if hands:
            hand = hands[0]
            x, y, w, h = hand['bbox']

            imgWhite = np.ones((IMG_SIZE, IMG_SIZE, 3), np.uint8) * 255

            # Safe crop
            h_img, w_img, _ = img.shape
            x1 = max(0, x - OFFSET)
            y1 = max(0, y - OFFSET)
            x2 = min(w_img, x + w + OFFSET)
            y2 = min(h_img, y + h + OFFSET)

            imgCrop = img[y1:y2, x1:x2]

            if imgCrop.size != 0:
                aspectRatio = h / w

                try:
                    if aspectRatio > 1:
                        k = IMG_SIZE / h
                        wCal = math.ceil(k * w)
                        imgResize = cv2.resize(imgCrop, (wCal, IMG_SIZE))
                        wGap = math.ceil((IMG_SIZE - wCal) / 2)
                        imgWhite[:, wGap:wCal + wGap] = imgResize
                    else:
                        k = IMG_SIZE / w
                        hCal = math.ceil(k * h)
                        imgResize = cv2.resize(imgCrop, (IMG_SIZE, hCal))
                        hGap = math.ceil((IMG_SIZE - hCal) / 2)
                        imgWhite[hGap:hCal + hGap, :] = imgResize
                except Exception as e:
                    print(f"[ERROR] Resize failed: {e}")
                    return

                # Limit prediction rate
                if time.time() - self.last_pred_time > 0.2:
                    try:
                        prediction, index = self.classifier.getPrediction(imgWhite, draw=False)
                        self.confidence = max(prediction)

                        # ✅ FIX 1: Bounds check before accessing labels
                        if self.confidence > CONFIDENCE_THRESHOLD:
                            if 0 <= index < len(self.labels):
                                self.smooth_predictions.append(self.labels[index])
                            else:
                                print(f"[WARNING] Index {index} out of range for {len(self.labels)} labels.")

                        if self.smooth_predictions:
                            self.final_prediction = max(
                                set(self.smooth_predictions),
                                key=self.smooth_predictions.count
                            )

                        # Generate heatmap
                        heatmap = make_gradcam_heatmap(self.classifier.data, self.classifier.model, "Conv_1", index)
                        if heatmap is not None:
                            heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
                            heatmap = np.uint8(255 * heatmap)
                            heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
                            superimposed_img = cv2.addWeighted(imgWhite, 0.6, heatmap, 0.4, 0)
                            
                            heatRGB = cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB)
                            heat_qt = QImage(heatRGB.data, IMG_SIZE, IMG_SIZE, 3 * IMG_SIZE, QImage.Format_RGB888)
                            self.heatmap_label.setPixmap(QPixmap.fromImage(heat_qt))

                    except Exception as e:
                        print(f"[ERROR] Prediction failed: {e}")

                    self.last_pred_time = time.time()

                # Update prediction labels in UI
                self.pred_label.setText(f"Prediction: {self.final_prediction}")
                conf_pct = int(self.confidence * 100)
                self.conf_label.setText(f"Confidence: {conf_pct}%")

                # Draw bounding box and label on frame
                cv2.rectangle(imgOutput, (x1, y1 - 40), (x1 + 200, y1),
                              (0, 255, 0), cv2.FILLED)
                cv2.putText(imgOutput,
                            f"{self.final_prediction} ({self.confidence:.2f})",
                            (x1 + 5, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 0, 0), 2)
                cv2.rectangle(imgOutput, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Convert to Qt image
        imgRGB = cv2.cvtColor(imgOutput, cv2.COLOR_BGR2RGB)
        h, w, ch = imgRGB.shape
        qt_img = QImage(imgRGB.data, w, h, ch * w, QImage.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(qt_img))

    # ================= BUTTON FUNCTIONS =================
    def add_letter(self):
        if self.final_prediction:
            if time.time() - self.last_added_time > 0.8:
                self.text_output += self.final_prediction
                self.text_box.setText(self.text_output)
                self.last_added_time = time.time()

    def clear_text(self):
        self.text_output = ""
        self.text_box.setText("")

    def backspace(self):
        self.text_output = self.text_output[:-1]
        self.text_box.setText(self.text_output)

    def save_text(self):
        if self.text_output.strip():
            filename = f"output_{int(time.time())}.txt"
            with open(filename, "w") as f:
                f.write(self.text_output)
            QMessageBox.information(self, "Saved", f"Saved as {filename}")
        else:
            QMessageBox.warning(self, "Empty", "Nothing to save!")

    def speak_text(self):
        if self.text_output.strip():
            speak(self.text_output)
        else:
            QMessageBox.warning(self, "Empty", "Nothing to speak!")

    def closeEvent(self, event):
        self.timer.stop()
        self.cap.release()
        event.accept()

# ================= RUN =================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # Dark palette
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(30, 30, 30))
    palette.setColor(QPalette.WindowText, Qt.white)
    palette.setColor(QPalette.Base, QColor(20, 20, 20))
    palette.setColor(QPalette.AlternateBase, QColor(40, 40, 40))
    palette.setColor(QPalette.Text, Qt.white)
    palette.setColor(QPalette.Button, QColor(45, 45, 45))
    palette.setColor(QPalette.ButtonText, Qt.white)
    app.setPalette(palette)

    window = SignApp()
    window.show()
    sys.exit(app.exec_())