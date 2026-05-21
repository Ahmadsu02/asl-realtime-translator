# 🤟 ASL Real-time Translator

A real-time American Sign Language (ASL) translator that runs fully offline — no internet, no GPU, no extra hardware required. Built with Python, MediaPipe, and TensorFlow.

---

# Names
### Ahmad Sublaban & Leen Alwawi

---
## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [How It Works](#how-it-works)
- [Supported Gestures](#supported-gestures)

---

## Overview

This project translates ASL gestures into text and speech in real-time using a webcam. It supports two modes:
- **Words Mode** — recognizes 20 full ASL gestures
- **Letters Mode** — recognizes A-Z letters and 0-9 digits

The system uses an ensemble of three deep learning models (BiLSTM, BiGRU, CNN-LSTM) for word recognition, and a lightweight dense neural network for letter recognition.

---

## Features

- ✅ Real-time gesture recognition via webcam
- ✅ Two recognition modes: Words & Letters
- ✅ Sentence builder — automatically builds sentences from detected gestures
- ✅ Text-to-Speech output using pyttsx3 (offline)
- ✅ Learning library with animated GIFs for each gesture
- ✅ Confidence threshold system (65% for words, 70% for letters)
- ✅ Early prediction at 15 frames — no need to wait for full 30 frames
- ✅ Fully offline — no internet or GPU required
- ✅ Works on any standard computer with a webcam

---

## Project Structure

```
ASL-Translator/
│
├── collect_data.py        # Record gesture videos via webcam
├── preprocess.py          # Extract landmarks & compute motion features
├── train_model.py         # Train ensemble models (BiLSTM, BiGRU, CNN-LSTM)
├── train_letters.py       # Train letters/digits classifier
├── main.py                # Main application (PyQt6 GUI)
├── analyze_errors.py      # Error analysis tools
├── requirements.txt       # Python dependencies
│
├── raw_videos/            # Recorded gesture videos (created after collect_data.py)
├── processed_data/        # Processed landmark sequences (created after preprocess.py)
├── trained_models_ensemble/   # Trained ensemble models (created after train_model.py)
├── trained_models_letters/    # Trained letters model (created after train_letters.py)
├── gesture_gifs/          # GIF animations for the learning library
└── asl_dataset/           # Static images for letters/digits training
```

---

## Requirements

- **Python 3.11** (required — TensorFlow 2.13 is not compatible with Python 3.13+)
- Webcam (built-in or external)

### Main Libraries

| Library | Version | Purpose |
|---|---|---|
| TensorFlow | 2.13.0 | Model training & inference |
| MediaPipe | 0.10.9 | Hand landmark detection |
| OpenCV | ≥4.8.0 | Video processing |
| PyQt6 | ≥6.4.0 | GUI |
| pyttsx3 | ≥2.90 | Text-to-Speech (offline) |
| scikit-learn | ≥1.3.0 | Data splitting & preprocessing |
| numpy | <2 | Numerical operations |

---

## Installation

**1. Clone the repository**
```bash
git clone https://github.com/your-username/asl-translator.git
cd asl-translator
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

---

## Usage

### Run the Application
```bash
python main.py
```
The application opens directly as a desktop app — no browser or server needed.

---

### Full Pipeline (Training from Scratch)

If you want to train the models yourself, follow these steps in order:

**Step 1 — Collect gesture videos**
```bash
python collect_data.py
```
Use SPACE to record, N for next gesture, P for previous, Q to quit.

**Step 2 — Process videos & extract features**
```bash
python preprocess.py
```
Extracts hand landmarks using MediaPipe and computes motion features.
Output: `processed_data/dataset_motion_features.pkl`

**Step 3 — Train ensemble models**
```bash
python train_model.py
```
Trains BiLSTM, BiGRU, and CNN-LSTM models.
Output: `trained_models_ensemble/`

**Step 4 — Train letters model**
```bash
python train_letters.py
```
Trains a static gesture classifier for A-Z and 0-9.
Output: `trained_models_letters/`

**Step 5 — Run the application**
```bash
python main.py
```

---

## How It Works

### Feature Extraction
Each video frame is processed by MediaPipe to detect 21 hand landmarks (x, y, z) per hand. For two hands, this gives 126 values per frame. The system then computes:
- **Velocity** — difference between consecutive frames (126 values)
- **Acceleration** — difference between consecutive velocities (126 values)

Total: **378 features per frame** across a sequence of **30 frames**.

### Model Architecture
Three models are trained as an ensemble:
- **BiLSTM** — Bidirectional LSTM, captures temporal patterns in both directions
- **BiGRU** — Bidirectional GRU, faster alternative to LSTM with similar accuracy
- **CNN-LSTM** — CNN extracts spatial features (30→15 frames), LSTM captures temporal patterns

Final prediction uses **Soft Voting** — averaging the probability outputs of all three models.

### Confidence System
- Words Mode requires **≥65% confidence** and a **≥10% gap** between top two predictions
- Letters Mode requires **≥70% confidence**
- Early prediction triggers at **15 frames** (no need to wait for full 30 frames)

### Letters Mode — Hold to Confirm
To confirm a letter, the user holds their hand still for **1.5 seconds**. A 3-second cooldown prevents duplicate letters.

---

## Supported Gestures

| Gesture | Emoji | Gesture | Emoji |
|---|---|---|---|
| hello | 👋 | stop | ✋ |
| thanks | 🙏 | loveyou | 🤟 |
| yes | ✅ | good | 👍 |
| no | ❌ | I | 👆 |
| help | 🆘 | father | 👨 |
| please | 🤲 | mother | 👩 |
| sorry | 😔 | want | 🫳 |
| what | 🤷 | cat | 🐱 |
| more | ➕ | goto | 🚶 |
| sign | 🤙 | done | 🎉 |

**Letters Mode:** A-Z (26 letters) + 0-9 (10 digits) = 36 classes

---

## Hardware Requirements

- No GPU required — runs on CPU only
- Any standard computer with a webcam
- Minimum 4GB RAM recommended