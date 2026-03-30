"""
ASL Real-time Detector — PyQt6 Modern UI
Dark luxury aesthetic with smooth animations
"""
import sys
import cv2
import numpy as np
import pickle
from collections import deque
import os
import threading
import queue
from datetime import datetime
import time

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QFrame, QTextEdit, QSizePolicy,
    QGraphicsDropShadowEffect, QProgressBar
)
from PyQt6.QtCore import (
    Qt, QTimer, QThread, pyqtSignal, QPropertyAnimation,
    QEasingCurve, QRect, pyqtProperty, QObject
)
from PyQt6.QtGui import (
    QImage, QPixmap, QFont, QFontDatabase, QPainter,
    QColor, QLinearGradient, QPen, QBrush, QPainterPath,
    QRadialGradient
)

import pyttsx3

# ── Config ──────────────────────────────────────────────────────
SEQUENCE_LENGTH      = 30
CONFIDENCE_THRESHOLD = 0.65
CONFIDENCE_GAP       = 0.10

MODEL_SEARCH_PATHS = [
    ('trained_models_ensemble/model_gru/model.keras',      'trained_models_ensemble/ensemble_metadata.pkl'),
    ('trained_models_ensemble/model_lstm/model.keras',     'trained_models_ensemble/ensemble_metadata.pkl'),
    ('trained_models_ensemble/model_cnn_lstm/model.keras', 'trained_models_ensemble/ensemble_metadata.pkl'),
]

GESTURE_EMOJI = {
    'hello': '👋', 'thanks': '🙏', 'yes': '✅', 'no': '❌',
    'help': '🆘', 'please': '🤲', 'sorry': '😔', 'stop': '✋',
    'loveyou': '🤟', 'good': '👍', 'I': '👆', 'father': '👨',
    'mother': '👩', 'want': '🫳', 'what': '🤷', 'cat': '🐱',
    'more': '➕', 'goto': '🚶', 'sign': '🤙', 'done': '🎉',
    'none': '⬜',
}

GESTURE_COLOR = {
    'hello': '#00E5A0', 'thanks': '#4FC3F7', 'yes': '#00E5A0',
    'no': '#FF5252', 'help': '#FFB300', 'please': '#CE93D8',
    'sorry': '#FFB300', 'stop': '#FF5252', 'loveyou': '#F48FB1',
    'good': '#00E5A0', 'I': '#4FC3F7', 'father': '#64B5F6',
    'mother': '#F48FB1', 'want': '#CE93D8', 'what': '#FFB300',
    'cat': '#80CBC4', 'more': '#00E5A0', 'goto': '#4FC3F7',
    'sign': '#CE93D8', 'done': '#00E5A0',
    'none': '#555555',
}

# ── Palette ──────────────────────────────────────────────────────
BG_DEEP    = "#080C10"
BG_PANEL   = "#0D1117"
BG_CARD    = "#161B22"
BG_CARD2   = "#1C2128"
ACCENT     = "#00E5A0"
ACCENT2    = "#4FC3F7"
TEXT_PRI   = "#E6EDF3"
TEXT_SEC   = "#8B949E"
TEXT_DIM   = "#3D444D"
BORDER     = "#21262D"

# ── TTS ─────────────────────────────────────────────────────────
tts_queue = queue.Queue()

def tts_worker():
    while True:
        try:
            text = tts_queue.get(timeout=1)
            if text is None:
                break
            try:
                engine = pyttsx3.init()
                engine.setProperty('rate', 160)
                engine.setProperty('volume', 0.9)
                voices = engine.getProperty('voices')
                if voices:
                    engine.setProperty('voice', voices[0].id)
                engine.say(text)
                engine.runAndWait()
                engine.stop()
                del engine
            except:
                pass
            tts_queue.task_done()
        except queue.Empty:
            continue

def speak(text):
    while tts_queue.qsize() > 0:
        try:
            tts_queue.get_nowait(); tts_queue.task_done()
        except: break
    tts_queue.put(text)


# ── Feature Extraction ──────────────────────────────────────────
def extract_landmarks(hand_lm):
    pts = []
    for lm in hand_lm.landmark:
        pts.extend([lm.x, lm.y, lm.z])
    return np.array(pts)

def normalize_landmarks(lm):
    lm = lm.reshape(-1, 3) - lm.reshape(-1, 3)[0]
    d  = np.max(np.linalg.norm(lm, axis=1))
    if d > 0: lm /= d
    return lm.flatten()

def extract_two_hands_features(results):
    if not results.multi_hand_landmarks:
        return None
    if len(results.multi_hand_landmarks) >= 2:
        left = right = None
        for idx, hlm in enumerate(results.multi_hand_landmarks):
            label = results.multi_handedness[idx].classification[0].label
            if label == "Left":  left  = hlm
            else:                right = hlm
        if left and right:
            lf = normalize_landmarks(extract_landmarks(left))
            rf = normalize_landmarks(extract_landmarks(right))
            return np.concatenate([lf, rf])
        return None
    else:
        hlm   = results.multi_hand_landmarks[0]
        feats = normalize_landmarks(extract_landmarks(hlm))
        zeros = np.zeros(63)
        label = results.multi_handedness[0].classification[0].label
        return np.concatenate([feats, zeros] if label == "Left" else [zeros, feats])

def compute_motion_features(buf):
    arr = np.array(list(buf))
    vel = np.zeros_like(arr); acc = np.zeros_like(arr)
    for i in range(1, len(arr)): vel[i] = arr[i] - arr[i-1]
    for i in range(1, len(vel)): acc[i] = vel[i] - vel[i-1]
    return np.concatenate([arr, vel, acc], axis=1)

def predict_gesture(buf, model, gesture_names, use_motion=True):
    if len(buf) < 15:  # ← انتظر 15 فريم بس بدل 30
        return "Detecting...", 0.0

    # لو buffer أقل من 30 — كمّل بتكرار آخر فريم
    if len(buf) < SEQUENCE_LENGTH:
        arr = list(buf)
        while len(arr) < SEQUENCE_LENGTH:
            arr.append(arr[-1])
        buf_complete = deque(arr)
    else:
        buf_complete = buf

    seq    = compute_motion_features(buf_complete) if use_motion else np.array(list(buf_complete))
    seq    = seq.reshape(1, SEQUENCE_LENGTH, -1)
    preds  = model.predict(seq, verbose=0)[0]
    max_idx    = np.argmax(preds)
    confidence = preds[max_idx]
    sorted_p   = np.sort(preds)[::-1]
    gap        = sorted_p[0] - (sorted_p[1] if len(sorted_p) > 1 else 0)
    if confidence < CONFIDENCE_THRESHOLD or gap < CONFIDENCE_GAP:
        return "Uncertain", confidence
    gesture = gesture_names[max_idx]
    if gesture == 'none':
        return "Uncertain", confidence
    return gesture, confidence

# ── Animated Ring Widget ─────────────────────────────────────────
class ConfidenceRing(QWidget):
    """Circular confidence indicator with smooth animation"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(180, 180)
        self._value    = 0.0
        self._color    = QColor(ACCENT)
        self._text     = "—"
        self._subtext  = ""

    def setValue(self, v, color=None, text="", subtext=""):
        self._value   = max(0.0, min(1.0, v))
        self._text    = text
        self._subtext = subtext
        if color:
            self._color = QColor(color)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h   = self.width(), self.height()
        cx, cy = w // 2, h // 2
        r      = min(w, h) // 2 - 14

        # Background circle
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(BG_CARD2))
        p.drawEllipse(cx - r - 8, cy - r - 8, (r + 8) * 2, (r + 8) * 2)

        # Track ring
        pen = QPen(QColor(BORDER), 6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(cx - r, cy - r, r * 2, r * 2)

        # Progress arc
        if self._value > 0:
            pen2 = QPen(self._color, 6)
            pen2.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen2)
            span = int(-self._value * 360 * 16)
            p.drawArc(cx - r, cy - r, r * 2, r * 2, 90 * 16, span)

        # Glow dot at tip
        if self._value > 0.02:
            angle_rad = (90 - self._value * 360) * 3.14159 / 180
            dx = r * np.cos(angle_rad)
            dy = -r * np.sin(angle_rad)
            glow = QRadialGradient(cx + dx, cy + dy, 8)
            glow.setColorAt(0, self._color)
            glow.setColorAt(1, QColor(0, 0, 0, 0))
            p.setBrush(QBrush(glow))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(int(cx + dx - 8), int(cy + dy - 8), 16, 16)

        # Center text
        p.setPen(QColor(TEXT_PRI))
        f = QFont("Segoe UI", 22, QFont.Weight.Bold)
        p.setFont(f)
        p.drawText(QRect(cx - r, cy - 22, r * 2, 28), Qt.AlignmentFlag.AlignCenter, self._text)

        p.setPen(QColor(TEXT_SEC))
        f2 = QFont("Segoe UI", 9)
        p.setFont(f2)
        p.drawText(QRect(cx - r, cy + 8, r * 2, 20), Qt.AlignmentFlag.AlignCenter, self._subtext)

        p.end()


# ── Pulse Label ──────────────────────────────────────────────────
class GestureDisplay(QWidget):
    """Big gesture name with emoji and color accent"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(110)
        self._gesture  = "No hand"
        self._emoji    = "🤚"
        self._color    = QColor("#555555")
        self._alpha    = 255

    def setGesture(self, gesture, emoji, color):
        self._gesture = gesture.upper()
        self._emoji   = emoji
        self._color   = QColor(color)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()

        # Subtle gradient background
        grad = QLinearGradient(0, 0, w, 0)
        c = self._color
        grad.setColorAt(0, QColor(c.red(), c.green(), c.blue(), 18))
        grad.setColorAt(1, QColor(0, 0, 0, 0))
        p.setBrush(QBrush(grad))
        p.setPen(Qt.PenStyle.NoPen)
        path = QPainterPath()
        path.addRoundedRect(0, 0, w, h, 12, 12)
        p.drawPath(path)

        # Left accent bar
        p.setBrush(self._color)
        p.drawRoundedRect(0, 16, 4, h - 32, 2, 2)

        # Emoji
        p.setPen(QColor(TEXT_PRI))
        ef = QFont("Segoe UI Emoji", 30)
        p.setFont(ef)
        p.drawText(QRect(16, 0, 56, h), Qt.AlignmentFlag.AlignVCenter, self._emoji)

        # Gesture name
        p.setPen(self._color)
        gf = QFont("Segoe UI", 28, QFont.Weight.Bold)
        p.setFont(gf)
        p.drawText(QRect(78, 0, w - 78, h - 20),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                   self._gesture)

        p.end()


# ── Card Widget ──────────────────────────────────────────────────
def make_card(title="", bg=BG_CARD):
    frame = QFrame()
    frame.setStyleSheet(f"""
        QFrame {{
            background: {bg};
            border: 1px solid {BORDER};
            border-radius: 12px;
        }}
    """)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(8)
    if title:
        lbl = QLabel(title)
        lbl.setStyleSheet(f"color: {TEXT_DIM}; font: 700 9px 'Segoe UI'; letter-spacing: 2px; border: none;")
        layout.addWidget(lbl)
    return frame, layout


# ── Stat Badge ───────────────────────────────────────────────────
def make_stat(label, value, color=ACCENT):
    w  = QWidget()
    vl = QVBoxLayout(w)
    vl.setContentsMargins(0, 0, 0, 0)
    vl.setSpacing(2)
    v = QLabel(value)
    v.setStyleSheet(f"color: {color}; font: 700 22px 'Segoe UI'; border: none;")
    v.setAlignment(Qt.AlignmentFlag.AlignCenter)
    l = QLabel(label)
    l.setStyleSheet(f"color: {TEXT_DIM}; font: 400 10px 'Segoe UI'; border: none;")
    l.setAlignment(Qt.AlignmentFlag.AlignCenter)
    vl.addWidget(v)
    vl.addWidget(l)
    return w, v


# ── Main Window ──────────────────────────────────────────────────
class ASLMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ASL Translator")
        self.setMinimumSize(1280, 800)
        self.resize(1440, 860)
        self.setStyleSheet(f"QMainWindow {{ background: {BG_DEEP}; }}")

        # ── Load model ──
        self.model, self.metadata = self._load_model()
        if self.model is None:
            self._fatal("No trained model found!\n\nRun train_model.py first.")
            return

        if self.metadata:
            self.gesture_names   = self.metadata.get('gesture_names', [])
            shape                = self.metadata.get('input_shape', [0, 378])
            self.use_motion      = shape[1] > 126 if len(shape) > 1 else True
            self.model_accuracy = self.metadata.get('ensemble_accuracy', 0)
        else:
            self.gesture_names  = ['hello', 'thanks', 'yes', 'no', 'help', 'please', 'sorry',
            'stop', 'loveyou', 'good', 'I', 'father', 'mother',
            'want', 'what', 'cat','more', 'goto','sign','done']
            self.use_motion     = True
            self.model_accuracy = 0.0

        # ── State ──
        self.landmarks_buffer   = deque(maxlen=SEQUENCE_LENGTH)
        self.prediction_history = deque(maxlen=5)
        self.current_gesture    = "No hand"
        self.current_confidence = 0.0
        self.prev_gesture       = None
        self.show_landmarks     = False
        self.tts_enabled        = True
        self.is_paused          = False
        self.sentence_words     = []
        self.last_word_time     = 0
        self.total_detections   = 0
        self.gesture_counts     = {g: 0 for g in self.gesture_names}
        self.session_start      = datetime.now()
        self.fps                = 0.0
        self._fps_counter       = 0
        self._fps_time          = time.time()

        # ── MediaPipe ──
        import mediapipe as mp
        self.mp_hands    = mp.solutions.hands
        self.mp_drawing  = mp.solutions.drawing_utils
        self.mp_styles   = mp.solutions.drawing_styles
        self.hands       = self.mp_hands.Hands(
            static_image_mode=False, max_num_hands=2,
            min_detection_confidence=0.7, min_tracking_confidence=0.5
        )

        # ── Camera ──
        self.cap = cv2.VideoCapture(1)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)

        # ── Build UI ──
        self._build_ui()

        # ── Timer ──
        self.timer = QTimer()
        self.timer.timeout.connect(self._update_frame)
        self.timer.start(16)   # ~60 fps

        self.stats_timer = QTimer()
        self.stats_timer.timeout.connect(self._update_stats)
        self.stats_timer.start(1000)

    # ── Model Loader ────────────────────────────────────────────
    def _load_model(self):
        from tensorflow import keras
        for mp_, meta_ in MODEL_SEARCH_PATHS:
            if os.path.exists(mp_):
                try:
                    model = keras.models.load_model(mp_)
                    meta  = None
                    if os.path.exists(meta_):
                        with open(meta_, 'rb') as f:
                            meta = pickle.load(f)
                    print(f"✓ Loaded: {mp_}")
                    return model, meta
                except Exception as e:
                    print(f"  Failed {mp_}: {e}")
        return None, None

    # ── UI Builder ──────────────────────────────────────────────
    def _build_ui(self):
        root = QWidget()
        root.setStyleSheet(f"background: {BG_DEEP};")
        self.setCentralWidget(root)

        root_vl = QVBoxLayout(root)
        root_vl.setContentsMargins(0, 0, 0, 0)
        root_vl.setSpacing(0)

        # ═══ HEADER ═══
        header = QWidget()
        header.setFixedHeight(54)
        header.setStyleSheet(f"background: {BG_PANEL}; border-bottom: 1px solid {BORDER};")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(24, 0, 24, 0)

        title = QLabel("✋  ASL Translator")
        title.setStyleSheet(f"color: {TEXT_PRI}; font: 700 18px 'Segoe UI'; letter-spacing: 1px;")

        self.header_status = QLabel("● LIVE")
        self.header_status.setStyleSheet(f"color: {ACCENT}; font: 600 12px 'Segoe UI';")

        meta_lbl = QLabel(
            f"Accuracy {self.model_accuracy*100:.1f}%   ·   "
            f"{len(self.gesture_names)} gestures   ·   "
            f"Threshold {CONFIDENCE_THRESHOLD*100:.0f}%"
        )
        meta_lbl.setStyleSheet(f"color: {TEXT_DIM}; font: 400 11px 'Segoe UI';")

        hl.addWidget(title)
        hl.addWidget(self.header_status)
        hl.addStretch()
        hl.addWidget(meta_lbl)
        root_vl.addWidget(header)

        # ═══ BODY ═══
        body = QWidget()
        body.setStyleSheet(f"background: {BG_DEEP};")
        bl   = QHBoxLayout(body)
        bl.setContentsMargins(16, 16, 16, 16)
        bl.setSpacing(14)

        # ── LEFT (video) ──
        left_vl = QVBoxLayout()
        left_vl.setSpacing(10)

        # Video frame
        video_card = QFrame()
        video_card.setStyleSheet(f"""
            QFrame {{
                background: #000;
                border: 1px solid {BORDER};
                border-radius: 14px;
            }}
        """)
        vl_inner = QVBoxLayout(video_card)
        vl_inner.setContentsMargins(4, 4, 4, 4)
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(820, 560)
        self.video_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        vl_inner.addWidget(self.video_label)
        left_vl.addWidget(video_card, stretch=1)

        # Sentence builder
        sent_card, sent_layout = make_card("SENTENCE BUILDER")
        sent_card.setFixedHeight(72)
        sent_row = QHBoxLayout()
        sent_row.setSpacing(8)
        self.sentence_label = QLabel("—")
        self.sentence_label.setStyleSheet(
            f"color: {TEXT_PRI}; font: 600 17px 'Segoe UI'; border: none;"
        )
        clear_sent = QPushButton("✕")
        clear_sent.setFixedSize(28, 28)
        clear_sent.setStyleSheet(f"""
            QPushButton {{
                background: {BG_CARD2}; color: {TEXT_SEC};
                border: 1px solid {BORDER}; border-radius: 6px; font: 13px;
            }}
            QPushButton:hover {{ background: #d32f2f; color: white; }}
        """)
        clear_sent.clicked.connect(self._clear_sentence)
        sent_row.addWidget(self.sentence_label, stretch=1)
        sent_row.addWidget(clear_sent)
        sent_layout.addLayout(sent_row)
        left_vl.addWidget(sent_card)

        bl.addLayout(left_vl, stretch=1)

        # ── RIGHT PANEL ──
        right_vl = QVBoxLayout()
        right_vl.setSpacing(10)
        right_vl.setContentsMargins(0, 0, 0, 0)

        right_w = QWidget()
        right_w.setFixedWidth(300)
        right_w.setLayout(right_vl)

        # Detection card
        det_card, det_layout = make_card("DETECTION")

        self.gesture_display = GestureDisplay()
        det_layout.addWidget(self.gesture_display)

        # Confidence ring
        ring_row = QHBoxLayout()
        ring_row.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.conf_ring = ConfidenceRing()
        ring_row.addWidget(self.conf_ring)
        det_layout.addLayout(ring_row)

        # Buffer bar
        buf_row = QHBoxLayout()
        self.buf_label = QLabel(f"Buffer  0 / {SEQUENCE_LENGTH}")
        self.buf_label.setStyleSheet(f"color: {TEXT_DIM}; font: 400 10px 'Segoe UI'; border: none;")
        buf_row.addWidget(self.buf_label)
        buf_row.addStretch()
        det_layout.addLayout(buf_row)

        self.buf_bar = QProgressBar()
        self.buf_bar.setRange(0, SEQUENCE_LENGTH)
        self.buf_bar.setValue(0)
        self.buf_bar.setTextVisible(False)
        self.buf_bar.setFixedHeight(4)
        self.buf_bar.setStyleSheet(f"""
            QProgressBar {{ background: {BORDER}; border-radius: 2px; border: none; }}
            QProgressBar::chunk {{ background: {ACCENT2}; border-radius: 2px; }}
        """)
        det_layout.addWidget(self.buf_bar)
        right_vl.addWidget(det_card)

        # Controls card
        ctrl_card, ctrl_layout = make_card("CONTROLS")

        self.tts_btn = self._make_toggle("🔊  Text-to-Speech", True, self._toggle_tts)
        self.lm_btn  = self._make_toggle("👁  Show Landmarks",  False, self._toggle_landmarks)
        ctrl_layout.addWidget(self.tts_btn)
        ctrl_layout.addWidget(self.lm_btn)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.pause_btn = QPushButton("⏸  Pause")
        self.pause_btn.setFixedHeight(36)
        self.pause_btn.setStyleSheet(self._btn_style(BG_CARD2, BORDER))
        self.pause_btn.clicked.connect(self._toggle_pause)

        clr_btn = QPushButton("🗑  Clear")
        clr_btn.setFixedHeight(36)
        clr_btn.setStyleSheet(self._btn_style("#7f0000", "#b71c1c"))
        clr_btn.clicked.connect(self._clear_history)
        btn_row.addWidget(self.pause_btn)
        btn_row.addWidget(clr_btn)
        ctrl_layout.addLayout(btn_row)
        right_vl.addWidget(ctrl_card)

        # Stats card
        stats_card, stats_layout = make_card("SESSION")
        stats_row = QHBoxLayout()
        stats_row.setSpacing(0)

        self.stat_det_w,  self.stat_det  = make_stat("DETECTIONS", "0",      ACCENT)
        self.stat_fps_w,  self.stat_fps  = make_stat("FPS",         "0",      ACCENT2)
        self.stat_time_w, self.stat_time = make_stat("SESSION",     "00:00", TEXT_SEC)

        stats_row.addWidget(self.stat_det_w)
        stats_row.addWidget(self.stat_fps_w)
        stats_row.addWidget(self.stat_time_w)
        stats_layout.addLayout(stats_row)

        self.top_gesture_lbl = QLabel("Top gesture: —")
        self.top_gesture_lbl.setStyleSheet(
            f"color: {TEXT_DIM}; font: 400 10px 'Segoe UI'; border: none;"
        )
        self.top_gesture_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        stats_layout.addWidget(self.top_gesture_lbl)
        right_vl.addWidget(stats_card)

        # History card
        hist_card, hist_layout = make_card("HISTORY")
        self.history_box = QTextEdit()
        self.history_box.setReadOnly(True)
        self.history_box.setStyleSheet(f"""
            QTextEdit {{
                background: {BG_DEEP};
                color: {TEXT_SEC};
                font: 12px 'Courier New';
                border: 1px solid {BORDER};
                border-radius: 8px;
                padding: 8px;
            }}
        """)
        hist_layout.addWidget(self.history_box)
        right_vl.addWidget(hist_card, stretch=1)

        bl.addWidget(right_w)
        root_vl.addWidget(body, stretch=1)

        # ═══ STATUS BAR ═══
        sb = QWidget()
        sb.setFixedHeight(28)
        sb.setStyleSheet(f"background: {BG_PANEL}; border-top: 1px solid {BORDER};")
        sbl = QHBoxLayout(sb)
        sbl.setContentsMargins(20, 0, 20, 0)

        self.fps_lbl = QLabel("FPS: —")
        self.fps_lbl.setStyleSheet(f"color: {TEXT_DIM}; font: 400 11px 'Segoe UI';")

        self.status_lbl = QLabel("🟢  Ready")
        self.status_lbl.setStyleSheet(f"color: {ACCENT}; font: 400 11px 'Segoe UI';")

        sbl.addWidget(self.fps_lbl)
        sbl.addStretch()
        sbl.addWidget(self.status_lbl)
        root_vl.addWidget(sb)

    # ── Helpers ─────────────────────────────────────────────────
    def _btn_style(self, bg, border):
        return f"""
            QPushButton {{
                background: {bg}; color: {TEXT_PRI};
                border: 1px solid {border}; border-radius: 8px;
                font: 600 12px 'Segoe UI'; padding: 0 12px;
            }}
            QPushButton:hover {{ background: {border}; }}
        """

    def _make_toggle(self, text, default, callback):
        btn = QPushButton(text)
        btn.setCheckable(True)
        btn.setChecked(default)
        btn.setFixedHeight(34)
        btn.setStyleSheet(f"""
            QPushButton {{
                background: {BG_CARD2}; color: {TEXT_SEC};
                border: 1px solid {BORDER}; border-radius: 8px;
                font: 500 12px 'Segoe UI'; text-align: left; padding: 0 12px;
            }}
            QPushButton:checked {{
                background: rgba(0,229,160,0.12);
                color: {ACCENT}; border: 1px solid {ACCENT};
            }}
            QPushButton:hover {{ border-color: {ACCENT}; }}
        """)
        btn.clicked.connect(callback)
        return btn

    # ── Slots ────────────────────────────────────────────────────
    def _toggle_tts(self):
        self.tts_enabled = self.tts_btn.isChecked()

    def _toggle_landmarks(self):
        self.show_landmarks = self.lm_btn.isChecked()

    def _toggle_pause(self):
        self.is_paused = not self.is_paused
        self.pause_btn.setText("▶  Resume" if self.is_paused else "⏸  Pause")
        if self.is_paused:
            self.header_status.setText("⏸ PAUSED")
            self.header_status.setStyleSheet(f"color: #FFB300; font: 600 12px 'Segoe UI';")
        else:
            self.header_status.setText("● LIVE")
            self.header_status.setStyleSheet(f"color: {ACCENT}; font: 600 12px 'Segoe UI';")

    def _clear_history(self):
        self.history_box.clear()

    def _clear_sentence(self):
        self.sentence_words.clear()
        self.sentence_label.setText("—")

    def _add_to_history(self, gesture):
        ts    = datetime.now().strftime("%H:%M:%S")
        emoji = GESTURE_EMOJI.get(gesture.lower(), "🤚")
        entry = f"{emoji}  {gesture:<14} {ts}"
        self.history_box.prepend = lambda: None
        cursor = self.history_box.textCursor()
        from PyQt6.QtGui import QTextCursor
        cursor.movePosition(QTextCursor.MoveOperation.Start)
        self.history_box.setTextCursor(cursor)
        self.history_box.insertPlainText(entry + "\n")

    def _add_to_sentence(self, gesture):
        now = time.time()
        if now - self.last_word_time > 8 and self.sentence_words:
            self.sentence_words.clear()
        self.sentence_words.append(gesture)
        self.last_word_time = now
        self.sentence_label.setText("  ".join(self.sentence_words[-8:]))

    def _smooth_prediction(self, gesture, confidence):
        self.prediction_history.append((gesture, confidence))
        if len(self.prediction_history) < 3:
            return gesture, confidence
        recent = [g for g, _ in self.prediction_history]
        best   = max(set(recent), key=recent.count)
        avg_c  = np.mean([c for g, c in self.prediction_history if g == best])
        return best, avg_c

    # ── Frame Update ─────────────────────────────────────────────
    def _update_frame(self):
        if self.is_paused:
            return

        ret, frame = self.cap.read()
        if not ret:
            return

        frame     = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results   = self.hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            if self.show_landmarks:
                for hlm in results.multi_hand_landmarks:
                    self.mp_drawing.draw_landmarks(
                        frame, hlm,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_styles.get_default_hand_landmarks_style(),
                        self.mp_styles.get_default_hand_connections_style()
                    )
            feats = extract_two_hands_features(results)
            if feats is not None:
                self.landmarks_buffer.append(feats)
                raw_g, raw_c = predict_gesture(
                    self.landmarks_buffer, self.model,
                    self.gesture_names, self.use_motion
                )
                self.current_gesture, self.current_confidence = \
                    self._smooth_prediction(raw_g, raw_c)

                if self.current_gesture not in ("No hand", "Detecting...", "Uncertain"):
                    if self.current_gesture != self.prev_gesture:
                        if self.tts_enabled:
                            speak(self.current_gesture)
                        self._add_to_history(self.current_gesture)
                        self._add_to_sentence(self.current_gesture)
                        self.total_detections += 1
                        self.gesture_counts[self.current_gesture] = \
                            self.gesture_counts.get(self.current_gesture, 0) + 1
                        self.stat_det.setText(str(self.total_detections))
                        self.prev_gesture = self.current_gesture
            else:
                self.landmarks_buffer.clear()
                self.current_gesture    = "Detecting..."
                self.current_confidence = 0.0
        else:
            self.landmarks_buffer.clear()
            self.prediction_history.clear()
            self.current_gesture    = "No hand"
            self.current_confidence = 0.0
            self.prev_gesture       = None

        self._update_ui()
        self._update_fps_counter()

        # Display video
        h, w, ch = frame.shape
        img = QImage(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).data, w, h,
                     ch * w, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(img).scaled(
            self.video_label.width(), self.video_label.height(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.video_label.setPixmap(pix)

    def _update_ui(self):
        g = self.current_gesture
        c = self.current_confidence

        emoji = GESTURE_EMOJI.get(g.lower(), "🤚")
        color = GESTURE_COLOR.get(g.lower(), "#555555")

        if g == "No hand":
            self.gesture_display.setGesture("No hand", "🤚", "#555555")
            self.conf_ring.setValue(0, "#555555", "—", "no hand")
            self.status_lbl.setText("👁  Waiting for hand...")
            self.status_lbl.setStyleSheet(f"color: {TEXT_DIM}; font: 400 11px 'Segoe UI';")
        elif g == "Detecting...":
            self.gesture_display.setGesture("Detecting", "🔍", ACCENT2)
            self.conf_ring.setValue(
                len(self.landmarks_buffer) / SEQUENCE_LENGTH,
                ACCENT2, "...", "buffering"
            )
            self.status_lbl.setText("🔵  Collecting frames...")
            self.status_lbl.setStyleSheet(f"color: {ACCENT2}; font: 400 11px 'Segoe UI';")
        elif g == "Uncertain":
            self.gesture_display.setGesture("Uncertain", "❓", "#FFB300")
            self.conf_ring.setValue(c, "#FFB300", f"{c:.0%}", "uncertain")
            self.status_lbl.setText("🟡  Low confidence")
            self.status_lbl.setStyleSheet("color: #FFB300; font: 400 11px 'Segoe UI';")
        else:
            self.gesture_display.setGesture(g, emoji, color)
            self.conf_ring.setValue(c, color, f"{c:.0%}", "confidence")
            self.status_lbl.setText(f"🟢  {emoji} {g}")
            self.status_lbl.setStyleSheet(f"color: {ACCENT}; font: 400 11px 'Segoe UI';")

        buf = len(self.landmarks_buffer)
        self.buf_bar.setValue(buf)
        self.buf_label.setText(f"Buffer  {buf} / {SEQUENCE_LENGTH}")

    def _update_fps_counter(self):
        self._fps_counter += 1
        elapsed = time.time() - self._fps_time
        if elapsed >= 1.0:
            self.fps          = self._fps_counter / elapsed
            self._fps_counter = 0
            self._fps_time    = time.time()
            self.fps_lbl.setText(f"FPS: {self.fps:.1f}")
            self.stat_fps.setText(f"{self.fps:.0f}")

    def _update_stats(self):
        elapsed = datetime.now() - self.session_start
        h, rem  = divmod(int(elapsed.total_seconds()), 3600)
        m, s    = divmod(rem, 60)
        self.stat_time.setText(f"{h:02d}:{m:02d}" if h == 0 else f"{h}h{m:02d}m")
        if self.total_detections > 0:
            top = max(self.gesture_counts.items(), key=lambda x: x[1])
            if top[1] > 0:
                e = GESTURE_EMOJI.get(top[0], "")
                self.top_gesture_lbl.setText(f"Top: {e} {top[0]}  ({top[1]}×)")

    def _fatal(self, msg):
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.critical(self, "Error", msg)
        sys.exit(1)

    def closeEvent(self, event):
        tts_queue.put(None)
        self.timer.stop()
        self.stats_timer.stop()
        if hasattr(self, 'cap'):
            self.cap.release()
        if hasattr(self, 'hands'):
            self.hands.close()
        event.accept()


# ── Entry ────────────────────────────────────────────────────────
def main():
    tts_thread = threading.Thread(target=tts_worker, daemon=True)
    tts_thread.start()

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    win = ASLMainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()