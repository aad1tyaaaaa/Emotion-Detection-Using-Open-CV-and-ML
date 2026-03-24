# 😊 Real-Time Face Emotion Detection

> Detect human emotions live from your webcam using OpenCV and DeepFace — no training required.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat-square&logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green?style=flat-square&logo=opencv)
![DeepFace](https://img.shields.io/badge/DeepFace-Latest-orange?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

---

## 📌 About

This project performs **real-time face emotion detection** using a live webcam feed. It uses OpenCV's Haar Cascade for face detection and the DeepFace library (backed by a CNN trained on the FER2013 dataset) to classify emotions frame-by-frame.

Built as an ML project to demonstrate end-to-end real-time computer vision pipeline — from raw camera input to classified emotional output — without requiring manual model training.

---

## 🎯 Features

- 🎥 **Live webcam feed** — real-time processing, not static images
- 😶 **7 emotion classes** — Happy, Sad, Angry, Fear, Surprise, Disgust, Neutral
- 📊 **Emotion bar chart overlay** — confidence scores for all 7 emotions shown live
- 🟦 **Color-coded bounding boxes** — each emotion has a unique color
- ⚡ **Optimized performance** — analyzes every N frames to maintain smooth FPS
- 📸 **Screenshot capture** — save any frame with a keypress
- ⏸️ **Pause / resume** — freeze the feed anytime

---

## 🧠 How It Works

```
Webcam Frame
     ↓
Face Detection (Haar Cascade)
     ↓
Crop Face Region (ROI)
     ↓
DeepFace Emotion Analysis (FER2013 CNN)
     ↓
Draw Results on Frame (Bounding Box + Labels + Bar Chart)
     ↓
Display Live Feed
```

---

## 🗂️ Project Structure

```
realtime-emotion-detection/
│
├── realtime_emotion_detection.py   # Main script
├── requirements.txt                # Dependencies
├── screenshots/                    # Saved screenshots (auto-created)
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/realtime-emotion-detection.git
cd realtime-emotion-detection
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Or install directly:

```bash
pip install opencv-python deepface tf-keras numpy
```

> **Note:** The first run will automatically download the pre-trained model weights (~500MB). This is a one-time download.

---

## ▶️ Usage

```bash
python realtime_emotion_detection.py
```

### Keyboard Controls

| Key | Action |
|-----|--------|
| `Q` | Quit the application |
| `P` | Pause / Resume the feed |
| `S` | Save a screenshot |

---

## 🔧 Configuration

You can tweak these variables at the top of `realtime_emotion_detection.py`:

| Variable | Default | Description |
|----------|---------|-------------|
| `CAMERA_INDEX` | `0` | `0` = built-in webcam, `1` = external |
| `FRAME_WIDTH` | `1280` | Capture width in pixels |
| `FRAME_HEIGHT` | `720` | Capture height in pixels |
| `ANALYZE_EVERY_N` | `5` | Analyze emotion every N frames (lower = more accurate but slower) |
| `CONFIDENCE_THRESH` | `40` | Minimum confidence % to display emotion label |
| `SHOW_GRAPH` | `True` | Toggle the emotion bar chart overlay |

---

## 📦 Dependencies

| Library | Purpose |
|---------|---------|
| `opencv-python` | Webcam capture, face detection, drawing |
| `deepface` | Emotion classification using pre-trained CNN |
| `tf-keras` | Backend for DeepFace model inference |
| `numpy` | Frame array processing |

---

## 🧪 Dataset

The DeepFace emotion model is trained on **FER2013** (Facial Expression Recognition 2013):

- 35,887 grayscale face images
- 48×48 pixels each
- 7 emotion categories
- Source: [Kaggle FER2013](https://www.kaggle.com/datasets/msambare/fer2013)

---

## 📸 Sample Output

```
┌─────────────────────────────┐
│  [Webcam Feed]              │
│                             │
│   ┌──────────┐              │
│   │  😊 HAPPY│  HAPPY  ███  │
│   │  94%     │  SAD    █    │
│   └──────────┘  ANGRY  ░    │
│                 ...         │
│  FPS: 28.4                  │
└─────────────────────────────┘
```

---

## 🚀 Future Improvements

- [ ] Multi-face tracking with unique IDs per person
- [ ] Emotion history graph over time
- [ ] Export emotion log to CSV
- [ ] Custom-trained model on a domain-specific dataset
- [ ] GUI with Tkinter or PyQt

---

## 🛠️ Built With

- [OpenCV](https://opencv.org/) — Computer vision library
- [DeepFace](https://github.com/serengil/deepface) — Facial analysis framework
- [TensorFlow / Keras](https://www.tensorflow.org/) — Deep learning backend
- [FER2013](https://www.kaggle.com/datasets/msambare/fer2013) — Emotion dataset

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## 🙋‍♂️ Author

Made with ❤️ as an ML project.  
Feel free to fork, star ⭐, and contribute!
