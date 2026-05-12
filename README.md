# 🤟 Sign Language to Text and Speech Conversion System

> Real-time sign language recognition using deep learning, computer vision, and text-to-speech — built with Keras, OpenCV, MediaPipe, and Flask.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web_App-000000?logo=flask&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-5C3EE8?logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Overview

**SignLens** is an AI-powered system that detects **American Sign Language (ASL)** hand gestures in real time using a webcam. It recognizes **26 letters (A–Z)** and **9 digits (1–9)** and converts them into text, with built-in **text-to-speech (TTS)** functionality.

The project includes:
- A **Flask web application** with a modern dark-themed UI
- A **PyQt5 desktop GUI** with Grad-CAM heatmap visualization
- A **trained Keras model** (MobileNet-based) with the full training notebook

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🖐️ **Real-Time Detection** | Live webcam feed with hand tracking via MediaPipe |
| 🧠 **Deep Learning Model** | Keras/TensorFlow model trained on ASL dataset (35 classes) |
| 📝 **Text Composition** | Detected letters are composed into words and sentences |
| 🔊 **Text-to-Speech** | Speak composed text aloud using `pyttsx3` |
| 🎯 **Prediction Smoothing** | Rolling buffer of 15 frames eliminates jitter |
| 🔥 **Grad-CAM Heatmaps** | Visual explainability showing where the model focuses (desktop GUI) |
| ⌨️ **Keyboard Shortcuts** | Space, Backspace, Tab, and C keys for quick actions |
| 🌙 **Modern Dark UI** | Premium dark theme with responsive layout |

---

## 🏗️ Project Structure

```
sign_language_detection_LN/
├── frontend/
│   ├── app.py                  # Flask backend (MJPEG stream + REST APIs)
│   ├── final_gui.py            # PyQt5 desktop GUI with Grad-CAM
│   ├── static/
│   │   ├── style.css           # Dark theme stylesheet
│   │   └── app.js              # Client-side polling & UI logic
│   └── templates/
│       └── index.html          # Web interface template
├── training/
│   ├── keras_model.h5          # Trained Keras model (~2.4 MB)
│   ├── labels.txt              # 35 class labels (A-Z, 1-9)
│   ├── notebookd54c21a076.ipynb # Training notebook (Kaggle)
│   ├── results.png             # Training accuracy/loss curves
│   └── test_confusion_matrix.png # Test set confusion matrix
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.10+**
- **Webcam** (built-in or USB)
- **Windows / macOS / Linux**

### Installation

```bash
# Clone the repository
git clone https://github.com/kartiksuri10/sign_language_detection_LN.git
cd sign_language_detection_LN

# Install dependencies
pip install flask opencv-python numpy tensorflow cvzone mediapipe pyttsx3
```

### Run the Web App (Flask)

```bash
cd frontend
python app.py
```

Open **http://localhost:5000** in your browser.

### Run the Desktop App (PyQt5)

```bash
# Additional dependency
pip install PyQt5

cd frontend
python final_gui.py
```

---

## 🎮 Controls

### Web App

| Action | Button | Keyboard Shortcut |
|--------|--------|--------------------|
| Add detected letter | `+ Add Letter` | `Space` |
| Add space between words | — | `Tab` |
| Delete last character | `← Backspace` | `Backspace` |
| Clear all text | `× Clear` | `C` |
| Speak text aloud | `🔊 Speak` | — |

### Desktop App (PyQt5)

| Action | Keyboard |
|--------|----------|
| Add letter | `Space` |
| Backspace | `Backspace` |
| Clear text | `C` |
| Save to file | `S` |

---

## 🧠 Model Details

| Property | Value |
|----------|-------|
| **Architecture** | MobileNet (transfer learning) |
| **Input Size** | 300 × 300 × 3 |
| **Classes** | 35 (A–Z + 1–9) |
| **Format** | Keras H5 (`.h5`) |
| **Training Platform** | Kaggle / Google Teachable Machine |
| **Confidence Threshold** | 75% |

### Training Results

<p align="center">
  <img src="training/results.png" alt="Training Results" width="500"/>
</p>

### Confusion Matrix

<p align="center">
  <img src="training/test_confusion_matrix.png" alt="Confusion Matrix" width="500"/>
</p>

---

## 🔧 Architecture

```
┌─────────────┐     MJPEG Stream      ┌──────────────┐
│   Webcam    │ ──────────────────────▶│   Browser    │
│  (OpenCV)   │                        │  (index.html)│
└──────┬──────┘                        └──────┬───────┘
       │                                      │
       ▼                                      │ REST API
┌──────────────┐    Prediction JSON    ┌──────▼───────┐
│  MediaPipe   │ ────────────────────▶ │  Flask App   │
│  Hand Track  │                       │  (app.py)    │
└──────┬───────┘                       └──────┬───────┘
       │                                      │
       ▼                                      ▼
┌──────────────┐                       ┌──────────────┐
│  Keras Model │                       │   pyttsx3    │
│ (MobileNet)  │                       │    (TTS)     │
└──────────────┘                       └──────────────┘
```

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `flask` | Web server & API endpoints |
| `opencv-python` | Camera capture & image processing |
| `numpy` | Array manipulation |
| `tensorflow` | Deep learning inference |
| `cvzone` | Hand detection & classification wrappers |
| `mediapipe` | Hand landmark detection (used by cvzone) |
| `pyttsx3` | Offline text-to-speech |
| `PyQt5` | Desktop GUI (optional) |

---

## 🛣️ API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Serves the web UI |
| `/video_feed` | GET | MJPEG video stream |
| `/api/status` | GET | Current prediction, confidence, text |
| `/api/add_letter` | POST | Append detected letter to text |
| `/api/space` | POST | Add a space to text |
| `/api/backspace` | POST | Remove last character |
| `/api/clear` | POST | Clear all text |
| `/api/speak` | POST | Speak the composed text via TTS |

---

## 👥 Contributors

- **Kartik Suri** — Development & Training

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

<p align="center">
  Built with ❤️ using TensorFlow, OpenCV, and Flask
</p>
