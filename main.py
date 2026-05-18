"""
ASL Real-time Detector — PyQt6 Modern UI
صفحة Splash → Intro → Learn → Live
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
import math
from pathlib import Path

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QFrame, QTextEdit, QSizePolicy,
    QProgressBar, QScrollArea, QStackedWidget, QLineEdit
)
from PyQt6.QtCore import Qt, QTimer, QRect, QPropertyAnimation, QEasingCurve, pyqtProperty
from PyQt6.QtGui import (
    QImage, QPixmap, QFont, QPainter,
    QColor, QLinearGradient, QPen, QBrush, QPainterPath,
    QRadialGradient
)

import pyttsx3

# ── Config ──────────────────────────────────────────────────────
SEQUENCE_LENGTH      = 30
CONFIDENCE_THRESHOLD = 0.65
CONFIDENCE_GAP       = 0.10
GIF_DIR              = 'gesture_gifs'
LETTERS_MODEL_PATH   = 'trained_models_letters/letters_model.keras'
LETTERS_META_PATH    = 'trained_models_letters/letters_metadata.pkl'
LETTER_CONFIDENCE    = 0.70
LETTER_HOLD_TIME     = 1.5
LETTER_COOLDOWN      = 3.0
LETTER_WORD_GAP      = 5.0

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

BG_DEEP  = "#080C10"
BG_PANEL = "#0D1117"
BG_CARD  = "#161B22"
BG_CARD2 = "#1C2128"
ACCENT   = "#00E5A0"
ACCENT2  = "#4FC3F7"
ACCENT3  = "#CE93D8"
TEXT_PRI = "#E6EDF3"
TEXT_SEC = "#8B949E"
TEXT_DIM = "#3D444D"
BORDER   = "#21262D"

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

# Hand landmark normalized positions (for drawing in splash)
HAND_PTS = [
    (.50,.86),(.38,.76),(.31,.64),(.26,.54),(.21,.44),
    (.42,.56),(.37,.41),(.34,.31),(.32,.22),
    (.50,.54),(.48,.39),(.46,.28),(.44,.19),
    (.58,.56),(.58,.41),(.58,.30),(.57,.21),
    (.66,.60),(.68,.48),(.69,.38),(.70,.29)
]
HAND_CONN = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17)
]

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


# ── Feature Extraction ───────────────────────────────────────────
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

def extract_single_hand_features(results):
    if not results.multi_hand_landmarks:
        return None
    hand_lm   = results.multi_hand_landmarks[0]
    landmarks = []
    for lm in hand_lm.landmark:
        landmarks.extend([lm.x, lm.y, lm.z])
    landmarks = np.array(landmarks).reshape(-1, 3)
    wrist     = landmarks[0]
    landmarks = landmarks - wrist
    max_dist  = np.max(np.linalg.norm(landmarks, axis=1))
    if max_dist > 0:
        landmarks = landmarks / max_dist
    return landmarks.flatten()

def compute_motion_features(buf):
    arr      = np.array(list(buf))
    vel      = np.zeros_like(arr)
    acc      = np.zeros_like(arr)
    vel[1:]  = arr[1:] - arr[:-1]
    acc[1:]  = vel[1:] - vel[:-1]
    return np.concatenate([arr, vel, acc], axis=1)

def predict_gesture(buf, model, gesture_names, use_motion=True):
    if len(buf) < 15:
        return "Detecting...", 0.0
    if len(buf) < SEQUENCE_LENGTH:
        arr = list(buf)
        while len(arr) < SEQUENCE_LENGTH:
            arr.append(arr[-1])
        buf_complete = deque(arr)
    else:
        buf_complete = buf
    seq        = compute_motion_features(buf_complete) if use_motion else np.array(list(buf_complete))
    seq        = seq.reshape(1, SEQUENCE_LENGTH, -1)
    preds      = model.predict(seq, verbose=0)[0]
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

def predict_letter(features, letters_model, classes):
    if features is None:
        return "Detecting...", 0.0
    features   = features.reshape(1, -1)
    preds      = letters_model.predict(features, verbose=0)[0]
    max_idx    = np.argmax(preds)
    confidence = preds[max_idx]
    if confidence < LETTER_CONFIDENCE:
        return "Uncertain", confidence
    return classes[max_idx].upper(), confidence


# ── GIF Loader ──────────────────────────────────────────────────
def load_gif_frames(gesture, size=400):
    frames   = []
    gif_path = os.path.join(GIF_DIR, f'{gesture}.gif')
    if not os.path.exists(gif_path):
        return frames
    try:
        from PIL import Image, ImageSequence
        gif = Image.open(gif_path)
        for frame in ImageSequence.Iterator(gif):
            frame_rgb = frame.convert('RGB').resize((size, size))
            data      = frame_rgb.tobytes('raw', 'RGB')
            qimg      = QImage(data, size, size, QImage.Format.Format_RGB888)
            frames.append(QPixmap.fromImage(qimg))
    except Exception as e:
        print(f"  ⚠️ GIF error {gesture}: {e}")
    return frames


# ══════════════════════════════════════════════════════════════
# ── SPLASH SCREEN ─────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════
class SplashScreen(QWidget):
    """
    Cinematic splash screen يظهر مرة وحدة عند أول تشغيل.
    بعد انتهاء الأنيميشن بيصدر signal للـ MainWindow
    إنه ينتقل للـ IntroPage.
    """
    def __init__(self, on_learn, on_live, parent=None):
        super().__init__(parent)
        self.on_learn = on_learn
        self.on_live  = on_live

        # animation state
        self._already_played  = False    # الأنيميشن اشتغل قبل؟
        self._t               = 0.0      # global time
        self._hand_progress   = 0.0      # 0→1 رسم اليد
        self._bar_progress    = 0.0      # 0→100 progress bar
        self._bar_active      = False
        self._bar_done        = False
        self._msg_index       = 0
        self._msg_tick        = 0

        # fade-in alphas for each element (0→255)
        self._alpha_hand      = 0
        self._alpha_eyebrow   = 0   # غير مستخدم — حذفنا الجملة
        self._alpha_title     = 0
        self._alpha_subtitle  = 0
        self._alpha_divider   = 0.0  # 0→1 float (عرض الخط)
        self._alpha_names     = 0
        self._alpha_bar       = 0
        self._alpha_loadtxt   = 0
        self._alpha_buttons   = 0
        self._alpha_tag       = 0

        self._particles       = []
        self._init_particles()

        self._load_msgs = [
            "Initializing models...",
            "Warming up camera...",
        ]

        self._anim = QTimer()
        self._anim.timeout.connect(self._tick)
        self._anim.start(16)   # ~60 fps

        self._build_ui()

    # ── Particles ────────────────────────────────────────────
    def _init_particles(self):
        import random
        self._particles = []
        for _ in range(70):
            self._particles.append({
                'x':  random.random(),
                'y':  random.random(),
                'r':  random.uniform(0.3, 1.7),
                'dx': (random.random()-.5) * 0.0004,
                'dy': (random.random()-.5) * 0.0004,
                'a':  random.uniform(0.08, 0.5),
                'c':  QColor(ACCENT) if random.random() > .5 else QColor(ACCENT2),
            })

    # ── UI (buttons only — rest drawn in paintEvent) ──────────
    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addStretch()

        # invisible spacer so buttons sit at correct vertical pos
        self._btn_spacer = QWidget()
        self._btn_spacer.setFixedHeight(340)
        layout.addWidget(self._btn_spacer)

        btn_row = QWidget()
        btn_row_l = QHBoxLayout(btn_row)
        btn_row_l.setAlignment(Qt.AlignmentFlag.AlignCenter)
        btn_row_l.setSpacing(16)

        self._btn_learn = QPushButton("📚  Learn Signs")
        self._btn_learn.setFixedSize(180, 48)
        self._btn_learn.setStyleSheet(f"""
            QPushButton {{
                background: transparent; color: {ACCENT2};
                border: 1px solid {ACCENT2}; border-radius: 10px;
                font: 600 14px 'Segoe UI';
            }}
            QPushButton:hover {{ background: rgba(79,195,247,0.12); }}
        """)
        self._btn_learn.clicked.connect(self.on_learn)
        self._btn_learn.setVisible(False)

        self._btn_live = QPushButton("🎯  Start Translating")
        self._btn_live.setFixedSize(180, 48)
        self._btn_live.setStyleSheet(f"""
            QPushButton {{
                background: {ACCENT}; color: #000;
                border: none; border-radius: 10px;
                font: 700 14px 'Segoe UI';
            }}
            QPushButton:hover {{ background: #00ffb3; }}
        """)
        self._btn_live.clicked.connect(self.on_live)
        self._btn_live.setVisible(False)

        btn_row_l.addWidget(self._btn_learn)
        btn_row_l.addWidget(self._btn_live)
        layout.addWidget(btn_row)
        layout.addStretch()

    def reset(self):
        """لو الأنيميشن اشتغل قبل — بس اعرض الصفحة الثابتة"""
        if self._already_played:
            return   # ← لا تعيد الأنيميشن
        self._t               = 0.0
        self._hand_progress   = 0.0
        self._bar_progress    = 0.0
        self._bar_active      = False
        self._bar_done        = False
        self._msg_index       = 0
        self._msg_tick        = 0
        self._alpha_hand      = 0
        self._alpha_title     = 0
        self._alpha_subtitle  = 0
        self._alpha_divider   = 0.0
        self._alpha_names     = 0
        self._alpha_bar       = 0
        self._alpha_loadtxt   = 0
        self._alpha_buttons   = 0
        self._alpha_tag       = 0
        self._btn_learn.setVisible(False)
        self._btn_live.setVisible(False)
        self._init_particles()
        self.update()

    # ── Animation Tick ────────────────────────────────────────
    def _tick(self):
        self._t += 0.012

        # Hand draws in from t=0.1
        if self._t > 0.1:
            self._hand_progress = min(self._hand_progress + 0.016, 1.0)
            self._alpha_hand    = min(self._alpha_hand + 8, 255)

        # Title fade at t=1.3
        if self._t > 1.3:
            self._alpha_title = min(self._alpha_title + 6, 255)

        # Subtitle at t=1.9
        if self._t > 1.9:
            self._alpha_subtitle = min(self._alpha_subtitle + 5, 255)

        # Divider at t=2.2
        if self._t > 2.2:
            self._alpha_divider = min(self._alpha_divider + 0.03, 1.0)

        # Names at t=2.7
        if self._t > 2.7:
            self._alpha_names = min(self._alpha_names + 5, 255)

        # Bar at t=3.0
        if self._t > 3.0:
            self._alpha_bar     = min(self._alpha_bar + 8, 255)
            self._alpha_loadtxt = min(self._alpha_loadtxt + 8, 255)
            self._bar_active    = True

        if self._bar_active and not self._bar_done:
            self._bar_progress += 0.55
            self._msg_tick += 1
            if self._msg_tick % 110 == 0 and self._msg_index < len(self._load_msgs) - 1:
                self._msg_index += 1
            if self._bar_progress >= 100:
                self._bar_progress = 100
                self._bar_done     = True
                self._alpha_loadtxt = 0   # خبّي نص الـ loading

        # Tag at t=3.8
        if self._t > 3.8:
            self._alpha_tag = min(self._alpha_tag + 4, 255)

        # Buttons at t=4.5
        if self._t > 4.5:
            self._alpha_buttons = min(self._alpha_buttons + 6, 255)
            if self._alpha_buttons >= 255:
                self._already_played = True   # ← الأنيميشن خلص
            if self._alpha_buttons > 30:
                self._btn_learn.setVisible(True)
                self._btn_live.setVisible(True)
                opacity = self._alpha_buttons / 255.0
                self._btn_learn.setStyleSheet(f"""
                    QPushButton {{
                        background: transparent; color: {ACCENT2};
                        border: 1px solid {ACCENT2}; border-radius: 10px;
                        font: 600 14px 'Segoe UI';
                        opacity: {opacity:.2f};
                    }}
                    QPushButton:hover {{ background: rgba(79,195,247,0.12); }}
                """)

        self.update()

    # ── Paint ─────────────────────────────────────────────────
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()

        # Background
        p.fillRect(0, 0, W, H, QColor(BG_DEEP))

        # Particles
        for pt in self._particles:
            pt['x'] = (pt['x'] + pt['dx']) % 1.0
            pt['y'] = (pt['y'] + pt['dy']) % 1.0
            c = QColor(pt['c'])
            c.setAlpha(int(pt['a'] * 255))
            p.setBrush(c)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(int(pt['x']*W), int(pt['y']*H),
                          int(pt['r']*2), int(pt['r']*2))

        # Orbit rings
        cx, cy = W//2, H//2
        for radius, n, col, speed in [
            (min(W,H)*0.32, 5, ACCENT,  0.28),
            (min(W,H)*0.42, 4, ACCENT2,-0.18),
            (min(W,H)*0.52, 3, ACCENT3, 0.14),
        ]:
            for i in range(n):
                angle = self._t * speed + (i/n)*2*math.pi
                ox    = cx + math.cos(angle)*radius
                oy    = cy + math.sin(angle)*radius*0.30
                c2    = QColor(col)
                c2.setAlpha(40)
                p.setBrush(c2)
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(int(ox-3), int(oy-3), 6, 6)

        # Scan line
        scan_y = int(((math.sin(self._t*0.7)+1)/2) * H)
        scan_g = QLinearGradient(0, scan_y-30, 0, scan_y+30)
        scan_g.setColorAt(0, QColor(0,0,0,0))
        scan_g.setColorAt(.5, QColor(0,229,160,7))
        scan_g.setColorAt(1, QColor(0,0,0,0))
        p.setBrush(QBrush(scan_g))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRect(0, scan_y-30, W, 60)

        # Center Y reference
        center_y = H // 2 - 60

        # Hand SVG drawn with QPainter
        self._draw_hand(p, cx, center_y - 60, 110)

        # Title
        if self._alpha_title > 0:
            c3 = QColor(TEXT_PRI)
            c3.setAlpha(self._alpha_title)
            p.setPen(c3)
            p.setFont(QFont("Segoe UI", 38, QFont.Weight.Bold))
            p.drawText(QRect(0, center_y + 70, W, 56),
                       Qt.AlignmentFlag.AlignCenter,
                       "ASL Real Time Translator")

        # Subtitle
        if self._alpha_subtitle > 0:
            c4 = QColor(TEXT_SEC)
            c4.setAlpha(self._alpha_subtitle)
            p.setPen(c4)
            p.setFont(QFont("Segoe UI", 11))
            p.drawText(QRect(0, center_y + 132, W, 24),
                       Qt.AlignmentFlag.AlignCenter,
                       "REAL-TIME  ·  OFFLINE  ·  PRIVACY-FIRST")

        # Divider line
        if self._alpha_divider > 0:
            div_w    = int(260 * self._alpha_divider)
            div_x    = (W - div_w) // 2
            div_y    = center_y + 164
            div_grad = QLinearGradient(div_x, 0, div_x + div_w, 0)
            div_grad.setColorAt(0,   QColor(0,229,160,0))
            div_grad.setColorAt(0.5, QColor(0,229,160,120))
            div_grad.setColorAt(1,   QColor(0,229,160,0))
            p.setPen(QPen(QBrush(div_grad), 1))
            p.drawLine(div_x, div_y, div_x + div_w, div_y)

        # Names
        if self._alpha_names > 0:
            names_y = center_y + 178
            # Ahmad
            ca = QColor(ACCENT2); ca.setAlpha(self._alpha_names)
            p.setPen(ca)
            p.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
            p.drawText(QRect(0, names_y, W//2 + 30, 24),
                       Qt.AlignmentFlag.AlignRight, "Ahmad Sublaban")
            # &
            cand = QColor(TEXT_DIM); cand.setAlpha(self._alpha_names)
            p.setPen(cand)
            p.setFont(QFont("Segoe UI", 12))
            p.drawText(QRect(W//2 + 30, names_y, 40, 24),
                       Qt.AlignmentFlag.AlignCenter, "&")
            # Leen
            cl = QColor(ACCENT2); cl.setAlpha(self._alpha_names)
            p.setPen(cl)
            p.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
            p.drawText(QRect(W//2 + 70, names_y, W//2 - 70, 24),
                       Qt.AlignmentFlag.AlignLeft, "Leen Alwawi")

        bar_y = center_y + 220

        # Tag (bottom)
        if self._alpha_tag > 0:
            ctag = QColor(TEXT_DIM); ctag.setAlpha(self._alpha_tag)
            p.setPen(ctag)
            p.setFont(QFont("Segoe UI", 10))
            p.drawText(QRect(0, H - 32, W, 20),
                       Qt.AlignmentFlag.AlignCenter,
                       "Powered by Ensemble Deep Learning")

        p.end()

    def _draw_hand(self, p, cx, cy, size):
        """بيرسم اليد بالـ landmarks بناءً على hand_progress"""
        if self._alpha_hand == 0:
            return

        pts = [(int(cx + (nx - .5)*size*1.2),
                int(cy + (ny - .5)*size*1.4))
               for nx, ny in HAND_PTS]

        total_conn = len(HAND_CONN)
        drawn_conn = int(self._hand_progress * total_conn)

        # Connections
        for i in range(drawn_conn):
            a, b   = HAND_CONN[i]
            x1, y1 = pts[a]
            x2, y2 = pts[b]
            lc = QColor(0, 229, 160, int(self._alpha_hand * 0.18))
            p.setPen(QPen(lc, 1.3))
            p.drawLine(x1, y1, x2, y2)

        # Landmarks
        drawn_lm = min(int(self._hand_progress * len(pts) * 1.6), len(pts))
        p.setPen(Qt.PenStyle.NoPen)
        key_pts = {0, 4, 8, 12, 16, 20}
        for i in range(drawn_lm):
            x, y   = pts[i]
            is_key = i in key_pts
            col    = QColor(ACCENT if is_key else ACCENT2)
            col.setAlpha(self._alpha_hand)
            p.setBrush(col)
            r = 4 if is_key else 3
            p.drawEllipse(x-r, y-r, r*2, r*2)
            if is_key and self._hand_progress > .7:
                glow = QColor(ACCENT)
                glow.setAlpha(int(self._alpha_hand * 0.15))
                p.setBrush(glow)
                p.drawEllipse(x-r-4, y-r-4, (r+4)*2, (r+4)*2)


# ══════════════════════════════════════════════════════════════
# ── Sidebar Button ────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════
class SidebarBtn(QPushButton):
    def __init__(self, gesture, parent=None):
        super().__init__(parent)
        self.gesture  = gesture
        self.emoji    = GESTURE_EMOJI.get(gesture.lower(), '🤚')
        self.color    = GESTURE_COLOR.get(gesture.lower(), ACCENT)
        self.selected = False
        self.setText(f"{self.emoji}  {gesture.upper()}")
        self.setFixedHeight(44)
        self._update_style()

    def set_selected(self, val):
        self.selected = val
        self._update_style()

    def _hex_to_rgb(self, hex_color):
        h = hex_color.lstrip('#')
        r, g, b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
        return f"{r},{g},{b}"

    def _update_style(self):
        if self.selected:
            self.setStyleSheet(f"""
                QPushButton {{
                    background: rgba({self._hex_to_rgb(self.color)}, 0.15);
                    color: {self.color}; border: none;
                    border-left: 3px solid {self.color}; border-radius: 0px;
                    font: 600 13px 'Segoe UI'; text-align: left; padding: 0 16px;
                }}
            """)
        else:
            self.setStyleSheet(f"""
                QPushButton {{
                    background: transparent; color: {TEXT_SEC}; border: none;
                    border-left: 3px solid transparent; border-radius: 0px;
                    font: 500 13px 'Segoe UI'; text-align: left; padding: 0 16px;
                }}
                QPushButton:hover {{ background: {BG_CARD}; color: {TEXT_PRI}; }}
            """)


# ══════════════════════════════════════════════════════════════
# ── Intro Page ────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════
class IntroPage(QWidget):
    def __init__(self, on_learn, on_live, parent=None):
        super().__init__(parent)
        self.on_learn = on_learn
        self.on_live  = on_live
        self._angle   = 0
        self._build()
        self._anim_timer = QTimer()
        self._anim_timer.timeout.connect(self._tick)
        self._anim_timer.start(50)

    def _tick(self):
        self._angle = (self._angle + 1) % 360
        self.update()

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addStretch(2)

        emoji_lbl = QLabel("🤟")
        emoji_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        emoji_lbl.setStyleSheet("font-size: 80px; border: none; background: transparent;")
        layout.addWidget(emoji_lbl)
        layout.addSpacing(20)

        title = QLabel("ASL Translator")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet(
            f"color: {TEXT_PRI}; font: 800 52px 'Segoe UI'; "
            "background: transparent; border: none; letter-spacing: 2px;"
        )
        layout.addWidget(title)
        layout.addSpacing(12)

        sub = QLabel("Bridging worlds through the power of sign language")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setStyleSheet(
            f"color: {TEXT_SEC}; font: 400 16px 'Segoe UI'; background: transparent; border: none;"
        )
        layout.addWidget(sub)
        layout.addSpacing(8)

        stat = QLabel("70 million deaf people worldwide · 200+ sign languages")
        stat.setAlignment(Qt.AlignmentFlag.AlignCenter)
        stat.setStyleSheet(
            f"color: {TEXT_DIM}; font: 400 13px 'Segoe UI'; background: transparent; border: none;"
        )
        layout.addWidget(stat)
        layout.addSpacing(50)

        btn_row = QHBoxLayout()
        btn_row.setAlignment(Qt.AlignmentFlag.AlignCenter)
        btn_row.setSpacing(20)

        learn_btn = QPushButton("📚  Learn Signs")
        learn_btn.setFixedSize(200, 56)
        learn_btn.setStyleSheet(f"""
            QPushButton {{
                background: {BG_CARD}; color: {ACCENT2};
                border: 1px solid {ACCENT2}; border-radius: 12px;
                font: 600 15px 'Segoe UI';
            }}
            QPushButton:hover {{ background: rgba(79,195,247,0.12); }}
        """)
        learn_btn.clicked.connect(self.on_learn)

        live_btn = QPushButton("🎯  Start Translating")
        live_btn.setFixedSize(200, 56)
        live_btn.setStyleSheet(f"""
            QPushButton {{
                background: {ACCENT}; color: #000;
                border: none; border-radius: 12px;
                font: 700 15px 'Segoe UI';
            }}
            QPushButton:hover {{ background: #00ffb3; }}
        """)
        live_btn.clicked.connect(self.on_live)

        btn_row.addWidget(learn_btn)
        btn_row.addWidget(live_btn)
        layout.addLayout(btn_row)
        layout.addStretch(2)

        ver = QLabel("Real-time · Offline · Privacy-first")
        ver.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ver.setStyleSheet(
            f"color: {TEXT_DIM}; font: 400 11px 'Segoe UI'; background: transparent; border: none;"
        )
        layout.addWidget(ver)
        layout.addSpacing(20)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h   = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(BG_DEEP))
        cx, cy = w // 2, h // 2
        for i, (radius, alpha) in enumerate([(300, 15), (220, 20), (150, 25)]):
            angle_rad = math.radians(self._angle + i * 120)
            dx = math.cos(angle_rad) * 60
            dy = math.sin(angle_rad) * 40
            c  = QColor(ACCENT if i % 2 == 0 else ACCENT2)
            c.setAlpha(alpha)
            p.setPen(QPen(c, 1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(
                int(cx + dx - radius), int(cy + dy - radius),
                radius * 2, radius * 2
            )
        p.end()


# ══════════════════════════════════════════════════════════════
# ── Learn Page ────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════
class LearnPage(QWidget):
    def __init__(self, on_back, parent=None):
        super().__init__(parent)
        self.on_back         = on_back
        self.gesture_list    = []
        self.current_gesture = None
        self.gif_frames      = []
        self.current_frame   = 0
        self.sidebar_btns    = {}
        self.current_tab     = 'words'
        self.letters_list    = []
        self.letter_btns     = {}
        self.current_letter  = None

        self.gif_timer = QTimer()
        self.gif_timer.timeout.connect(self._next_gif_frame)

        self._load_gesture_list()
        self._load_letters_list()
        self._build()

        if self.gesture_list:
            self._select_gesture(self.gesture_list[0])

    def _load_gesture_list(self):
        if os.path.exists(GIF_DIR):
            self.gesture_list = [f.stem for f in sorted(Path(GIF_DIR).glob('*.gif'))]
        else:
            self.gesture_list = []

    def _load_letters_list(self):
        dataset_dir = 'asl_dataset'
        if os.path.exists(dataset_dir):
            all_items = sorted(os.listdir(dataset_dir))
            self.letters_list = [
                item for item in all_items
                if os.path.isdir(os.path.join(dataset_dir, item))
            ]
        else:
            self.letters_list = []

    def _get_first_image(self, letter):
        folder = os.path.join('asl_dataset', letter)
        if not os.path.exists(folder):
            return None
        images = sorted([
            f for f in os.listdir(folder)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])
        if not images:
            return None
        img_path = os.path.join(folder, images[0])
        img = cv2.imread(img_path)
        if img is None:
            return None
        img_rgb     = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (400, 400))
        h, w, ch    = img_resized.shape
        qimg        = QImage(img_resized.data, w, h, ch*w, QImage.Format.Format_RGB888)
        return QPixmap.fromImage(qimg)

    def stop(self):
        self.gif_timer.stop()

    def _tab_btn_style(self, active):
        if active:
            return f"""
                QPushButton {{
                    background: {BG_CARD}; color: {ACCENT};
                    border: none; border-bottom: 2px solid {ACCENT};
                    border-radius: 0px; font: 700 13px 'Segoe UI';
                    padding: 0 20px;
                }}
            """
        return f"""
            QPushButton {{
                background: transparent; color: {TEXT_SEC};
                border: none; border-bottom: 2px solid transparent;
                border-radius: 0px; font: 500 13px 'Segoe UI';
                padding: 0 20px;
            }}
            QPushButton:hover {{ color: {TEXT_PRI}; }}
        """

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = QWidget()
        header.setFixedHeight(60)
        header.setStyleSheet(f"background: {BG_PANEL}; border-bottom: 1px solid {BORDER};")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(20, 0, 20, 0)

        back_btn = QPushButton("← Back")
        back_btn.setFixedSize(80, 34)
        back_btn.setStyleSheet(f"""
            QPushButton {{
                background: {BG_CARD2}; color: {TEXT_SEC};
                border: 1px solid {BORDER}; border-radius: 8px;
                font: 600 12px 'Segoe UI';
            }}
            QPushButton:hover {{ color: {TEXT_PRI}; border-color: {ACCENT}; }}
        """)
        back_btn.clicked.connect(self.on_back)

        title = QLabel("📚  Sign Language Library")
        title.setStyleSheet(f"color: {TEXT_PRI}; font: 700 18px 'Segoe UI'; border: none;")

        hl.addWidget(back_btn)
        hl.addSpacing(20)
        hl.addWidget(title)
        hl.addStretch()
        root.addWidget(header)

        tabs_widget = QWidget()
        tabs_widget.setFixedHeight(44)
        tabs_widget.setStyleSheet(f"background: {BG_PANEL}; border-bottom: 1px solid {BORDER};")
        tabs_layout = QHBoxLayout(tabs_widget)
        tabs_layout.setContentsMargins(20, 0, 20, 0)
        tabs_layout.setSpacing(0)

        self.tab_words_btn = QPushButton("📚  Words & Gestures")
        self.tab_words_btn.setFixedHeight(44)
        self.tab_words_btn.setStyleSheet(self._tab_btn_style(True))
        self.tab_words_btn.clicked.connect(lambda: self._switch_tab('words'))

        self.tab_letters_btn = QPushButton("🔤  Letters & Numbers")
        self.tab_letters_btn.setFixedHeight(44)
        self.tab_letters_btn.setStyleSheet(self._tab_btn_style(False))
        self.tab_letters_btn.clicked.connect(lambda: self._switch_tab('letters'))

        tabs_layout.addWidget(self.tab_words_btn)
        tabs_layout.addWidget(self.tab_letters_btn)
        tabs_layout.addStretch()
        root.addWidget(tabs_widget)

        self.body_stack = QStackedWidget()
        self.body_stack.setStyleSheet(f"background: {BG_DEEP};")
        root.addWidget(self.body_stack, stretch=1)

        # Tab 1: Words
        words_widget  = QWidget()
        words_layout  = QHBoxLayout(words_widget)
        words_layout.setContentsMargins(0, 0, 0, 0)
        words_layout.setSpacing(0)

        sidebar = QWidget()
        sidebar.setFixedWidth(240)
        sidebar.setStyleSheet(f"background: {BG_PANEL}; border-right: 1px solid {BORDER};")
        sidebar_vl = QVBoxLayout(sidebar)
        sidebar_vl.setContentsMargins(0, 12, 0, 12)
        sidebar_vl.setSpacing(4)

        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("🔍  Search...")
        self.search_box.setFixedHeight(36)
        self.search_box.setStyleSheet(f"""
            QLineEdit {{
                background: {BG_CARD}; color: {TEXT_PRI};
                border: 1px solid {BORDER}; border-radius: 8px;
                font: 400 13px 'Segoe UI'; padding: 0 12px;
            }}
            QLineEdit:focus {{ border-color: {ACCENT}; }}
        """)
        self.search_box.textChanged.connect(self._filter_gestures)

        search_wrap = QHBoxLayout()
        search_wrap.setContentsMargins(12, 0, 12, 8)
        search_wrap.addWidget(self.search_box)
        sidebar_vl.addLayout(search_wrap)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet(f"""
            QScrollArea {{ background: transparent; border: none; }}
            QScrollBar:vertical {{ background: {BG_PANEL}; width: 4px; border-radius: 2px; }}
            QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 2px; }}
        """)

        self.sidebar_content = QWidget()
        self.sidebar_content.setStyleSheet("background: transparent;")
        self.sidebar_vl = QVBoxLayout(self.sidebar_content)
        self.sidebar_vl.setContentsMargins(0, 0, 0, 0)
        self.sidebar_vl.setSpacing(2)

        for gesture in self.gesture_list:
            btn = SidebarBtn(gesture)
            btn.clicked.connect(lambda checked, g=gesture: self._select_gesture(g))
            self.sidebar_btns[gesture] = btn
            self.sidebar_vl.addWidget(btn)

        self.sidebar_vl.addStretch()
        scroll.setWidget(self.sidebar_content)
        sidebar_vl.addWidget(scroll)
        words_layout.addWidget(sidebar)

        words_display    = QWidget()
        words_display.setStyleSheet(f"background: {BG_DEEP};")
        words_display_vl = QVBoxLayout(words_display)
        words_display_vl.setContentsMargins(40, 40, 40, 40)
        words_display_vl.setSpacing(24)
        words_display_vl.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.gesture_title = QLabel("Select a gesture")
        self.gesture_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.gesture_title.setStyleSheet(f"color: {TEXT_PRI}; font: 800 36px 'Segoe UI'; border: none;")
        words_display_vl.addWidget(self.gesture_title)

        gif_frame  = QFrame()
        gif_frame.setStyleSheet(f"QFrame {{ background: {BG_CARD}; border: 1px solid {BORDER}; border-radius: 20px; }}")
        gif_inner  = QVBoxLayout(gif_frame)
        gif_inner.setContentsMargins(20, 20, 20, 20)

        self.gif_label = QLabel("← Select a gesture from the list")
        self.gif_label.setFixedSize(400, 400)
        self.gif_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.gif_label.setStyleSheet(f"color: {TEXT_DIM}; font: 400 16px 'Segoe UI'; border: none;")
        gif_inner.addWidget(self.gif_label, alignment=Qt.AlignmentFlag.AlignCenter)
        words_display_vl.addWidget(gif_frame, alignment=Qt.AlignmentFlag.AlignCenter)
        words_layout.addWidget(words_display, stretch=1)
        self.body_stack.addWidget(words_widget)

        # Tab 2: Letters & Numbers
        letters_widget  = QWidget()
        letters_layout  = QHBoxLayout(letters_widget)
        letters_layout.setContentsMargins(0, 0, 0, 0)
        letters_layout.setSpacing(0)

        letters_sidebar = QWidget()
        letters_sidebar.setFixedWidth(240)
        letters_sidebar.setStyleSheet(f"background: {BG_PANEL}; border-right: 1px solid {BORDER};")
        letters_sidebar_vl = QVBoxLayout(letters_sidebar)
        letters_sidebar_vl.setContentsMargins(0, 12, 0, 12)
        letters_sidebar_vl.setSpacing(4)

        self.letters_search_box = QLineEdit()
        self.letters_search_box.setPlaceholderText("🔍  Search...")
        self.letters_search_box.setFixedHeight(36)
        self.letters_search_box.setStyleSheet(f"""
            QLineEdit {{
                background: {BG_CARD}; color: {TEXT_PRI};
                border: 1px solid {BORDER}; border-radius: 8px;
                font: 400 13px 'Segoe UI'; padding: 0 12px;
            }}
            QLineEdit:focus {{ border-color: {ACCENT}; }}
        """)
        self.letters_search_box.textChanged.connect(self._filter_letters)

        letters_search_wrap = QHBoxLayout()
        letters_search_wrap.setContentsMargins(12, 0, 12, 8)
        letters_search_wrap.addWidget(self.letters_search_box)
        letters_sidebar_vl.addLayout(letters_search_wrap)

        letters_scroll = QScrollArea()
        letters_scroll.setWidgetResizable(True)
        letters_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        letters_scroll.setStyleSheet(f"""
            QScrollArea {{ background: transparent; border: none; }}
            QScrollBar:vertical {{ background: {BG_PANEL}; width: 4px; border-radius: 2px; }}
            QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 2px; }}
        """)

        self.letters_sidebar_content = QWidget()
        self.letters_sidebar_content.setStyleSheet("background: transparent;")
        self.letters_sidebar_vl = QVBoxLayout(self.letters_sidebar_content)
        self.letters_sidebar_vl.setContentsMargins(0, 0, 0, 0)
        self.letters_sidebar_vl.setSpacing(2)

        for item in self.letters_list:
            is_digit = item.isdigit()
            emoji    = "🔢" if is_digit else "🔤"
            color    = ACCENT2 if is_digit else ACCENT3
            btn      = QPushButton(f"{emoji}  {item.upper()}")
            btn.setFixedHeight(40)
            btn.setStyleSheet(f"""
                QPushButton {{
                    background: transparent; color: {TEXT_SEC}; border: none;
                    border-left: 3px solid transparent; border-radius: 0px;
                    font: 500 13px 'Segoe UI'; text-align: left; padding: 0 16px;
                }}
                QPushButton:hover {{ background: {BG_CARD}; color: {TEXT_PRI}; }}
            """)
            btn.clicked.connect(lambda checked, i=item: self._select_letter(i))
            self.letter_btns[item] = btn
            self.letters_sidebar_vl.addWidget(btn)

        self.letters_sidebar_vl.addStretch()
        letters_scroll.setWidget(self.letters_sidebar_content)
        letters_sidebar_vl.addWidget(letters_scroll)
        letters_layout.addWidget(letters_sidebar)

        letters_display    = QWidget()
        letters_display.setStyleSheet(f"background: {BG_DEEP};")
        letters_display_vl = QVBoxLayout(letters_display)
        letters_display_vl.setContentsMargins(40, 40, 40, 40)
        letters_display_vl.setSpacing(24)
        letters_display_vl.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.letter_title = QLabel("Select a letter or number")
        self.letter_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.letter_title.setStyleSheet(f"color: {TEXT_PRI}; font: 800 36px 'Segoe UI'; border: none;")
        letters_display_vl.addWidget(self.letter_title)

        letter_img_frame  = QFrame()
        letter_img_frame.setStyleSheet(f"QFrame {{ background: {BG_CARD}; border: 1px solid {BORDER}; border-radius: 20px; }}")
        letter_img_inner  = QVBoxLayout(letter_img_frame)
        letter_img_inner.setContentsMargins(20, 20, 20, 20)

        self.letter_img_label = QLabel("← Select from the list")
        self.letter_img_label.setFixedSize(400, 400)
        self.letter_img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.letter_img_label.setStyleSheet(f"color: {TEXT_DIM}; font: 400 16px 'Segoe UI'; border: none;")
        letter_img_inner.addWidget(self.letter_img_label, alignment=Qt.AlignmentFlag.AlignCenter)
        letters_display_vl.addWidget(letter_img_frame, alignment=Qt.AlignmentFlag.AlignCenter)
        letters_layout.addWidget(letters_display, stretch=1)
        self.body_stack.addWidget(letters_widget)

    def _switch_tab(self, tab):
        self.current_tab = tab
        if tab == 'words':
            self.body_stack.setCurrentIndex(0)
            self.tab_words_btn.setStyleSheet(self._tab_btn_style(True))
            self.tab_letters_btn.setStyleSheet(self._tab_btn_style(False))
        else:
            self.body_stack.setCurrentIndex(1)
            self.tab_words_btn.setStyleSheet(self._tab_btn_style(False))
            self.tab_letters_btn.setStyleSheet(self._tab_btn_style(True))
            if not self.current_letter and self.letters_list:
                self._select_letter(self.letters_list[0])

    def _select_letter(self, item):
        if self.current_letter and self.current_letter in self.letter_btns:
            old_color = ACCENT2 if self.current_letter.isdigit() else ACCENT3
            self.letter_btns[self.current_letter].setStyleSheet(f"""
                QPushButton {{
                    background: transparent; color: {TEXT_SEC}; border: none;
                    border-left: 3px solid transparent; border-radius: 0px;
                    font: 500 13px 'Segoe UI'; text-align: left; padding: 0 16px;
                }}
                QPushButton:hover {{ background: {BG_CARD}; color: {TEXT_PRI}; }}
            """)
        self.current_letter = item
        is_digit = item.isdigit()
        color    = ACCENT2 if is_digit else ACCENT3
        emoji    = "🔢" if is_digit else "🔤"
        bg_rgba  = "rgba(79,195,247,0.1)" if is_digit else "rgba(206,147,216,0.1)"
        self.letter_btns[item].setStyleSheet(f"""
            QPushButton {{
                background: {bg_rgba}; color: {color}; border: none;
                border-left: 3px solid {color}; border-radius: 0px;
                font: 600 13px 'Segoe UI'; text-align: left; padding: 0 16px;
            }}
        """)
        self.letter_title.setText(f"{emoji}  {item.upper()}")
        self.letter_title.setStyleSheet(f"color: {color}; font: 800 36px 'Segoe UI'; border: none;")
        pixmap = self._get_first_image(item)
        if pixmap:
            self.letter_img_label.setPixmap(pixmap)
            self.letter_img_label.setStyleSheet("border: none;")
        else:
            self.letter_img_label.setText("No image available")
            self.letter_img_label.setStyleSheet(f"color: {TEXT_DIM}; font: 400 16px 'Segoe UI'; border: none;")

    def _filter_letters(self, text):
        text = text.lower().strip()
        for item, btn in self.letter_btns.items():
            btn.setVisible(text == '' or text in item.lower())

    def _select_gesture(self, gesture):
        if self.current_gesture and self.current_gesture in self.sidebar_btns:
            self.sidebar_btns[self.current_gesture].set_selected(False)
        self.current_gesture = gesture
        if gesture in self.sidebar_btns:
            self.sidebar_btns[gesture].set_selected(True)
        self.gif_timer.stop()
        self.gif_frames    = load_gif_frames(gesture, size=400)
        self.current_frame = 0
        color = GESTURE_COLOR.get(gesture.lower(), ACCENT)
        emoji = GESTURE_EMOJI.get(gesture.lower(), '🤚')
        self.gesture_title.setText(f"{emoji}  {gesture.upper()}")
        self.gesture_title.setStyleSheet(f"color: {color}; font: 800 36px 'Segoe UI'; border: none;")
        if self.gif_frames:
            self.gif_label.setPixmap(self.gif_frames[0])
            self.gif_label.setStyleSheet("border: none;")
            self.gif_timer.start(80)
        else:
            self.gif_label.setText("No GIF available")
            self.gif_label.setStyleSheet(f"color: {TEXT_DIM}; font: 400 16px 'Segoe UI'; border: none;")

    def _next_gif_frame(self):
        if self.gif_frames:
            self.current_frame = (self.current_frame + 1) % len(self.gif_frames)
            self.gif_label.setPixmap(self.gif_frames[self.current_frame])

    def _filter_gestures(self, text):
        text = text.lower().strip()
        for gesture, btn in self.sidebar_btns.items():
            btn.setVisible(text == '' or text in gesture.lower())

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(0, 0, self.width(), self.height(), QColor(BG_DEEP))
        p.end()


# ══════════════════════════════════════════════════════════════
# ── Shared Widgets ────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════
class ConfidenceRing(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(180, 180)
        self._value   = 0.0
        self._color   = QColor(ACCENT)
        self._text    = "—"
        self._subtext = ""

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
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(BG_CARD2))
        p.drawEllipse(cx-r-8, cy-r-8, (r+8)*2, (r+8)*2)
        pen = QPen(QColor(BORDER), 6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen); p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(cx-r, cy-r, r*2, r*2)
        if self._value > 0:
            pen2 = QPen(self._color, 6)
            pen2.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen2)
            p.drawArc(cx-r, cy-r, r*2, r*2, 90*16, int(-self._value*360*16))
        if self._value > 0.02:
            angle_rad = (90 - self._value*360)*3.14159/180
            dx = r * np.cos(angle_rad); dy = -r * np.sin(angle_rad)
            glow = QRadialGradient(cx+dx, cy+dy, 8)
            glow.setColorAt(0, self._color); glow.setColorAt(1, QColor(0,0,0,0))
            p.setBrush(QBrush(glow)); p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(int(cx+dx-8), int(cy+dy-8), 16, 16)
        p.setPen(QColor(TEXT_PRI))
        p.setFont(QFont("Segoe UI", 22, QFont.Weight.Bold))
        p.drawText(QRect(cx-r, cy-22, r*2, 28), Qt.AlignmentFlag.AlignCenter, self._text)
        p.setPen(QColor(TEXT_SEC))
        p.setFont(QFont("Segoe UI", 9))
        p.drawText(QRect(cx-r, cy+8, r*2, 20), Qt.AlignmentFlag.AlignCenter, self._subtext)
        p.end()


class GestureDisplay(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(110)
        self._gesture = "No hand"
        self._emoji   = "🤚"
        self._color   = QColor("#555555")

    def setGesture(self, gesture, emoji, color):
        self._gesture = gesture.upper()
        self._emoji   = emoji
        self._color   = QColor(color)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        c    = self._color
        grad = QLinearGradient(0, 0, w, 0)
        grad.setColorAt(0, QColor(c.red(), c.green(), c.blue(), 18))
        grad.setColorAt(1, QColor(0,0,0,0))
        p.setBrush(QBrush(grad)); p.setPen(Qt.PenStyle.NoPen)
        path = QPainterPath(); path.addRoundedRect(0,0,w,h,12,12)
        p.drawPath(path)
        p.setBrush(c)
        p.drawRoundedRect(0, 16, 4, h-32, 2, 2)
        p.setPen(QColor(TEXT_PRI))
        p.setFont(QFont("Segoe UI Emoji", 30))
        p.drawText(QRect(16, 0, 56, h), Qt.AlignmentFlag.AlignVCenter, self._emoji)
        p.setPen(c)
        p.setFont(QFont("Segoe UI", 28, QFont.Weight.Bold))
        p.drawText(QRect(78, 0, w-78, h-20),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                   self._gesture)
        p.end()


def make_card(title="", bg=BG_CARD):
    frame = QFrame()
    frame.setStyleSheet(f"QFrame {{ background: {bg}; border: 1px solid {BORDER}; border-radius: 12px; }}")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(8)
    if title:
        lbl = QLabel(title)
        lbl.setStyleSheet(f"color: {TEXT_DIM}; font: 700 9px 'Segoe UI'; letter-spacing: 2px; border: none;")
        layout.addWidget(lbl)
    return frame, layout

def make_stat(label, value, color=ACCENT):
    w  = QWidget()
    vl = QVBoxLayout(w)
    vl.setContentsMargins(0,0,0,0); vl.setSpacing(2)
    v = QLabel(value)
    v.setStyleSheet(f"color: {color}; font: 700 22px 'Segoe UI'; border: none;")
    v.setAlignment(Qt.AlignmentFlag.AlignCenter)
    l = QLabel(label)
    l.setStyleSheet(f"color: {TEXT_DIM}; font: 400 10px 'Segoe UI'; border: none;")
    l.setAlignment(Qt.AlignmentFlag.AlignCenter)
    vl.addWidget(v); vl.addWidget(l)
    return w, v


# ══════════════════════════════════════════════════════════════
# ── Live Page ─────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════
class LivePage(QWidget):
    def __init__(self, words_model, words_metadata, gesture_names, use_motion,
                 model_accuracy, letters_model, letters_classes, on_back, parent=None):
        super().__init__(parent)
        self.words_model     = words_model
        self.letters_model   = letters_model
        self.letters_classes = letters_classes
        self.gesture_names   = gesture_names
        self.use_motion      = use_motion
        self.model_accuracy  = model_accuracy
        self.on_back         = on_back
        self.current_mode    = 'words'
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
        self.gesture_counts     = {}
        self.session_start      = datetime.now()
        self.fps                = 0.0
        self._fps_counter       = 0
        self._fps_time          = time.time()
        self._current_letter    = None
        self._letter_hold_start = 0
        self._last_added_time   = 0
        self._letter_confirmed  = False
        self._letter_word       = ""

        import mediapipe as mp
        self.mp_hands   = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_styles  = mp.solutions.drawing_styles
        self.hands      = self.mp_hands.Hands(
            static_image_mode=False, max_num_hands=2,
            min_detection_confidence=0.7, min_tracking_confidence=0.5
        )
        self.cap = cv2.VideoCapture(1)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)

        self._build_ui()
        self.timer = QTimer()
        self.timer.timeout.connect(self._update_frame)
        self.timer.start(16)
        self.stats_timer = QTimer()
        self.stats_timer.timeout.connect(self._update_stats)
        self.stats_timer.start(1000)

    def stop(self):
        self.timer.stop(); self.stats_timer.stop()
        if hasattr(self, 'cap'): self.cap.release()
        if hasattr(self, 'hands'): self.hands.close()

    def _build_ui(self):
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        header = QWidget()
        header.setFixedHeight(54)
        header.setStyleSheet(f"background: {BG_PANEL}; border-bottom: 1px solid {BORDER};")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(24, 0, 24, 0)

        back_btn = QPushButton("← Back")
        back_btn.setFixedSize(80, 34)
        back_btn.setStyleSheet(f"""
            QPushButton {{
                background: {BG_CARD2}; color: {TEXT_SEC};
                border: 1px solid {BORDER}; border-radius: 8px;
                font: 600 12px 'Segoe UI';
            }}
            QPushButton:hover {{ color: {TEXT_PRI}; border-color: {ACCENT}; }}
        """)
        back_btn.clicked.connect(self.on_back)

        title = QLabel("✋  ASL Translator")
        title.setStyleSheet(f"color: {TEXT_PRI}; font: 700 18px 'Segoe UI'; letter-spacing: 1px;")

        self.header_status = QLabel("● LIVE")
        self.header_status.setStyleSheet(f"color: {ACCENT}; font: 600 12px 'Segoe UI';")

        self.meta_lbl = QLabel(
            f"Accuracy {self.model_accuracy*100:.1f}%   ·   "
            f"{len(self.gesture_names)} gestures   ·   Words Mode"
        )
        self.meta_lbl.setStyleSheet(f"color: {TEXT_DIM}; font: 400 11px 'Segoe UI';")

        hl.addWidget(back_btn); hl.addSpacing(16)
        hl.addWidget(title); hl.addWidget(self.header_status)
        hl.addStretch(); hl.addWidget(self.meta_lbl)
        root_layout.addWidget(header)

        body = QWidget()
        body.setStyleSheet(f"background: {BG_DEEP};")
        bl = QHBoxLayout(body)
        bl.setContentsMargins(16, 16, 16, 16)
        bl.setSpacing(14)

        left_vl = QVBoxLayout(); left_vl.setSpacing(10)
        video_card = QFrame()
        video_card.setStyleSheet(f"QFrame {{ background: #000; border: 1px solid {BORDER}; border-radius: 14px; }}")
        vl_inner = QVBoxLayout(video_card)
        vl_inner.setContentsMargins(4, 4, 4, 4)
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(820, 560)
        self.video_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        vl_inner.addWidget(self.video_label)
        left_vl.addWidget(video_card, stretch=1)

        sent_card, sent_layout = make_card("SENTENCE BUILDER")
        sent_card.setFixedHeight(72)
        sent_row = QHBoxLayout(); sent_row.setSpacing(8)
        self.sentence_label = QLabel("—")
        self.sentence_label.setStyleSheet(f"color: {TEXT_PRI}; font: 600 17px 'Segoe UI'; border: none;")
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

        right_vl = QVBoxLayout()
        right_vl.setSpacing(10); right_vl.setContentsMargins(0,0,0,0)
        right_w = QWidget(); right_w.setFixedWidth(300); right_w.setLayout(right_vl)

        det_card, det_layout = make_card("DETECTION")
        self.gesture_display = GestureDisplay()
        det_layout.addWidget(self.gesture_display)
        ring_row = QHBoxLayout(); ring_row.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.conf_ring = ConfidenceRing()
        ring_row.addWidget(self.conf_ring)
        det_layout.addLayout(ring_row)
        buf_row = QHBoxLayout()
        self.buf_label = QLabel(f"Buffer  0 / {SEQUENCE_LENGTH}")
        self.buf_label.setStyleSheet(f"color: {TEXT_DIM}; font: 400 10px 'Segoe UI'; border: none;")
        buf_row.addWidget(self.buf_label); buf_row.addStretch()
        det_layout.addLayout(buf_row)
        self.buf_bar = QProgressBar()
        self.buf_bar.setRange(0, SEQUENCE_LENGTH); self.buf_bar.setValue(0)
        self.buf_bar.setTextVisible(False); self.buf_bar.setFixedHeight(4)
        self.buf_bar.setStyleSheet(f"""
            QProgressBar {{ background: {BORDER}; border-radius: 2px; border: none; }}
            QProgressBar::chunk {{ background: {ACCENT2}; border-radius: 2px; }}
        """)
        det_layout.addWidget(self.buf_bar)
        right_vl.addWidget(det_card)

        ctrl_card, ctrl_layout = make_card("CONTROLS")
        self.mode_btn = QPushButton("💬  Words Mode")
        self.mode_btn.setCheckable(True); self.mode_btn.setChecked(False)
        self.mode_btn.setFixedHeight(40)
        self.mode_btn.setStyleSheet(f"""
            QPushButton {{
                background: rgba(0,229,160,0.12); color: {ACCENT};
                border: 1px solid {ACCENT}; border-radius: 8px;
                font: 700 13px 'Segoe UI';
            }}
            QPushButton:checked {{
                background: rgba(206,147,216,0.12); color: {ACCENT3};
                border: 1px solid {ACCENT3};
            }}
        """)
        self.mode_btn.clicked.connect(self._toggle_mode)
        ctrl_layout.addWidget(self.mode_btn)

        self.letter_preview = QLabel("")
        self.letter_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.letter_preview.setStyleSheet(f"color: {ACCENT3}; font: 700 20px 'Segoe UI'; border: none;")
        ctrl_layout.addWidget(self.letter_preview)

        self.tts_btn = self._make_toggle("🔊  Text-to-Speech", True,  self._toggle_tts)
        self.lm_btn  = self._make_toggle("👁  Show Landmarks",  False, self._toggle_landmarks)
        ctrl_layout.addWidget(self.tts_btn)
        ctrl_layout.addWidget(self.lm_btn)

        btn_row2 = QHBoxLayout(); btn_row2.setSpacing(8)
        self.pause_btn = QPushButton("⏸  Pause")
        self.pause_btn.setFixedHeight(36)
        self.pause_btn.setStyleSheet(self._btn_style(BG_CARD2, BORDER))
        self.pause_btn.clicked.connect(self._toggle_pause)
        clr_btn = QPushButton("🗑  Clear")
        clr_btn.setFixedHeight(36)
        clr_btn.setStyleSheet(self._btn_style("#7f0000", "#b71c1c"))
        clr_btn.clicked.connect(self._clear_history)
        btn_row2.addWidget(self.pause_btn); btn_row2.addWidget(clr_btn)
        ctrl_layout.addLayout(btn_row2)
        right_vl.addWidget(ctrl_card)

        stats_card, stats_layout = make_card("SESSION")
        stats_row = QHBoxLayout(); stats_row.setSpacing(0)
        self.stat_det_w,  self.stat_det  = make_stat("DETECTIONS", "0",     ACCENT)
        self.stat_fps_w,  self.stat_fps  = make_stat("FPS",         "0",     ACCENT2)
        self.stat_time_w, self.stat_time = make_stat("SESSION",     "00:00", TEXT_SEC)
        stats_row.addWidget(self.stat_det_w)
        stats_row.addWidget(self.stat_fps_w)
        stats_row.addWidget(self.stat_time_w)
        stats_layout.addLayout(stats_row)
        self.top_gesture_lbl = QLabel("Top gesture: —")
        self.top_gesture_lbl.setStyleSheet(f"color: {TEXT_DIM}; font: 400 10px 'Segoe UI'; border: none;")
        self.top_gesture_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        stats_layout.addWidget(self.top_gesture_lbl)
        right_vl.addWidget(stats_card)

        hist_card, hist_layout = make_card("HISTORY")
        self.history_box = QTextEdit()
        self.history_box.setReadOnly(True)
        self.history_box.setStyleSheet(f"""
            QTextEdit {{
                background: {BG_DEEP}; color: {TEXT_SEC};
                font: 12px 'Courier New';
                border: 1px solid {BORDER}; border-radius: 8px; padding: 8px;
            }}
        """)
        hist_layout.addWidget(self.history_box)
        right_vl.addWidget(hist_card, stretch=1)

        bl.addWidget(right_w)
        root_layout.addWidget(body, stretch=1)

        sb = QWidget(); sb.setFixedHeight(28)
        sb.setStyleSheet(f"background: {BG_PANEL}; border-top: 1px solid {BORDER};")
        sbl = QHBoxLayout(sb); sbl.setContentsMargins(20, 0, 20, 0)
        self.fps_lbl = QLabel("FPS: —")
        self.fps_lbl.setStyleSheet(f"color: {TEXT_DIM}; font: 400 11px 'Segoe UI';")
        self.status_lbl = QLabel("🟢  Ready")
        self.status_lbl.setStyleSheet(f"color: {ACCENT}; font: 400 11px 'Segoe UI';")
        sbl.addWidget(self.fps_lbl); sbl.addStretch(); sbl.addWidget(self.status_lbl)
        root_layout.addWidget(sb)

    def _toggle_mode(self):
        if self.mode_btn.isChecked():
            self.current_mode = 'letters'
            self.mode_btn.setText("🔤  Letters Mode")
            self.landmarks_buffer.clear(); self.prediction_history.clear()
            self._current_letter = None; self._letter_confirmed = False
            self._letter_word = ""; self.letter_preview.setText("")
            self.header_status.setText("🔤 LETTERS")
            self.header_status.setStyleSheet(f"color: {ACCENT3}; font: 600 12px 'Segoe UI';")
            self.meta_lbl.setText(f"Letters Model · {len(self.letters_classes)} classes · Letters Mode")
        else:
            self.current_mode = 'words'
            self.mode_btn.setText("💬  Words Mode")
            self.landmarks_buffer.clear(); self.prediction_history.clear()
            self._current_letter = None; self._letter_confirmed = False
            self._letter_word = ""; self.letter_preview.setText("")
            self.header_status.setText("● LIVE")
            self.header_status.setStyleSheet(f"color: {ACCENT}; font: 600 12px 'Segoe UI';")
            self.meta_lbl.setText(
                f"Accuracy {self.model_accuracy*100:.1f}%   ·   "
                f"{len(self.gesture_names)} gestures   ·   Words Mode"
            )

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
        btn.setCheckable(True); btn.setChecked(default); btn.setFixedHeight(34)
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

    def _toggle_tts(self):       self.tts_enabled    = self.tts_btn.isChecked()
    def _toggle_landmarks(self): self.show_landmarks  = self.lm_btn.isChecked()
    def _clear_history(self):    self.history_box.clear()
    def _clear_sentence(self):
        self.sentence_words.clear()
        self._current_letter = None; self._letter_confirmed = False
        self._letter_word = ""; self.letter_preview.setText("")
        self.sentence_label.setText("—")

    def _toggle_pause(self):
        self.is_paused = not self.is_paused
        self.pause_btn.setText("▶  Resume" if self.is_paused else "⏸  Pause")
        if self.is_paused:
            self.header_status.setText("⏸ PAUSED")
            self.header_status.setStyleSheet("color: #FFB300; font: 600 12px 'Segoe UI';")
        else:
            txt   = "🔤 LETTERS" if self.current_mode == 'letters' else "● LIVE"
            color = ACCENT3     if self.current_mode == 'letters' else ACCENT
            self.header_status.setText(txt)
            self.header_status.setStyleSheet(f"color: {color}; font: 600 12px 'Segoe UI';")

    def _add_to_history(self, gesture):
        ts    = datetime.now().strftime("%H:%M:%S")
        emoji = "🔤" if self.current_mode == 'letters' else GESTURE_EMOJI.get(gesture.lower(), "🤚")
        entry = f"{emoji}  {gesture:<14} {ts}"
        from PyQt6.QtGui import QTextCursor
        cursor = self.history_box.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.Start)
        self.history_box.setTextCursor(cursor)
        self.history_box.insertPlainText(entry + "\n")

    def _add_to_sentence(self, word):
        now = time.time()
        gap = LETTER_WORD_GAP if self.current_mode == 'letters' else 8
        if now - self.last_word_time > gap and self.sentence_words:
            self.sentence_words.clear()
        if self.current_mode == 'letters':
            if (self.sentence_words and
                len(self.sentence_words[-1]) == 1 and
                self.sentence_words[-1].isalpha()):
                self.sentence_words[-1] += word
            else:
                self.sentence_words.append(word)
        else:
            self.sentence_words.append(word)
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
                        frame, hlm, self.mp_hands.HAND_CONNECTIONS,
                        self.mp_styles.get_default_hand_landmarks_style(),
                        self.mp_styles.get_default_hand_connections_style()
                    )

            if self.current_mode == 'words':
                feats = extract_two_hands_features(results)
                if feats is not None:
                    self.landmarks_buffer.append(feats)
                    raw_g, raw_c = predict_gesture(
                        self.landmarks_buffer, self.words_model,
                        self.gesture_names, self.use_motion
                    )
                    self.current_gesture, self.current_confidence = \
                        self._smooth_prediction(raw_g, raw_c)
                    if self.current_gesture not in ("No hand", "Detecting...", "Uncertain"):
                        if self.current_gesture != self.prev_gesture:
                            if self.tts_enabled: speak(self.current_gesture)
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
                feats  = extract_single_hand_features(results)
                letter, confidence = predict_letter(feats, self.letters_model, self.letters_classes)
                self.current_gesture    = letter
                self.current_confidence = confidence
                now = time.time()
                if letter not in ("Detecting...", "Uncertain"):
                    if letter != self._current_letter:
                        self._current_letter    = letter
                        self._letter_hold_start = now
                        self._letter_confirmed  = False
                    else:
                        hold_elapsed = now - self._letter_hold_start
                        if (not self._letter_confirmed and
                            hold_elapsed >= LETTER_HOLD_TIME and
                            now - self._last_added_time >= LETTER_COOLDOWN):
                            self._letter_confirmed = True
                            self._last_added_time  = now
                            self._letter_word     += letter
                            self._add_to_sentence(letter)
                            self._add_to_history(letter)
                            if self.tts_enabled: speak(letter)
                            self.total_detections += 1
                            self.stat_det.setText(str(self.total_detections))
                    hold_elapsed  = now - self._letter_hold_start
                    hold_progress = min(hold_elapsed / LETTER_HOLD_TIME, 1.0)
                    confirmed_tag = " ✓" if self._letter_confirmed else f" ({hold_progress:.0%})"
                    self.letter_preview.setText(f"✏️  {letter}{confirmed_tag}")
                else:
                    self._current_letter   = None
                    self._letter_confirmed = False
                    self.letter_preview.setText("")
        else:
            self.landmarks_buffer.clear(); self.prediction_history.clear()
            self.current_gesture    = "No hand"
            self.current_confidence = 0.0
            self.prev_gesture       = None

        self._update_ui()
        self._update_fps_counter()

        h, w, ch = frame.shape
        img = QImage(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).data,
                     w, h, ch*w, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(img).scaled(
            self.video_label.width(), self.video_label.height(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.video_label.setPixmap(pix)

    def _update_ui(self):
        g = self.current_gesture
        c = self.current_confidence
        if self.current_mode == 'letters':
            emoji = "🔤"; color = ACCENT3
        else:
            emoji = GESTURE_EMOJI.get(g.lower(), "🤚")
            color = GESTURE_COLOR.get(g.lower(), "#555555")

        if g == "No hand":
            self.gesture_display.setGesture("No hand", "🤚", "#555555")
            self.conf_ring.setValue(0, "#555555", "—", "no hand")
            self.status_lbl.setText("👁  Waiting for hand...")
            self.status_lbl.setStyleSheet(f"color: {TEXT_DIM}; font: 400 11px 'Segoe UI';")
        elif g == "Detecting...":
            self.gesture_display.setGesture("Detecting", "🔍", ACCENT2)
            self.conf_ring.setValue(len(self.landmarks_buffer)/SEQUENCE_LENGTH, ACCENT2, "...", "buffering")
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
            mode_tag = "🔤" if self.current_mode == 'letters' else emoji
            self.status_lbl.setText(f"🟢  {mode_tag} {g}")
            self.status_lbl.setStyleSheet(f"color: {color}; font: 400 11px 'Segoe UI';")

        buf = len(self.landmarks_buffer)
        self.buf_bar.setValue(buf)
        self.buf_label.setText(
            f"Buffer  {buf} / {SEQUENCE_LENGTH}" if self.current_mode == 'words'
            else "Letters Mode — Single Frame"
        )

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
        if self.gesture_counts:
            top = max(self.gesture_counts.items(), key=lambda x: x[1])
            if top[1] > 0:
                e = GESTURE_EMOJI.get(top[0], "🔤")
                self.top_gesture_lbl.setText(f"Top: {e} {top[0]}  ({top[1]}×)")


# ══════════════════════════════════════════════════════════════
# ── Main Window ───────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════
class ASLMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ASL Real Time Translator")
        self.setMinimumSize(1280, 800)
        self.resize(1440, 860)
        self.setStyleSheet(f"QMainWindow {{ background: {BG_DEEP}; }}")

        self.words_model, self.metadata = self._load_words_model()
        if self.words_model is None:
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Error", "No trained model found!\n\nRun train_model.py first.")
            sys.exit(1)

        if self.metadata:
            self.gesture_names  = self.metadata.get('gesture_names', [])
            shape               = self.metadata.get('input_shape', [0, 378])
            self.use_motion     = shape[1] > 126 if len(shape) > 1 else True
            self.model_accuracy = self.metadata.get('ensemble_accuracy', 0)
        else:
            self.gesture_names  = [
                'hello','thanks','yes','no','help','please','sorry',
                'stop','loveyou','good','I','father','mother',
                'want','what','cat','more','goto','sign','done'
            ]
            self.use_motion     = True
            self.model_accuracy = 0.0

        self.letters_model, self.letters_classes = self._load_letters_model()

        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)

        # ── الصفحات الأربع ──
        self.splash_page = SplashScreen(
            on_learn = self._go_learn,
            on_live  = self._go_live
        )
        self.intro_page  = IntroPage(on_learn=self._go_learn, on_live=self._go_live)
        self.learn_page  = LearnPage(on_back=self._go_intro)
        self.live_page   = None

        self.stack.addWidget(self.splash_page)  # 0  ← يبدأ هون
        self.stack.addWidget(self.intro_page)   # 1
        self.stack.addWidget(self.learn_page)   # 2
        self.stack.setCurrentIndex(0)           # ← splash أول شي

    def _load_words_model(self):
        from tensorflow import keras
        for mp_, meta_ in MODEL_SEARCH_PATHS:
            if os.path.exists(mp_):
                try:
                    model = keras.models.load_model(mp_)
                    meta  = None
                    if os.path.exists(meta_):
                        with open(meta_, 'rb') as f:
                            meta = pickle.load(f)
                    print(f"✓ Words model loaded: {mp_}")
                    return model, meta
                except Exception as e:
                    print(f"  Failed {mp_}: {e}")
        return None, None

    def _load_letters_model(self):
        from tensorflow import keras
        if os.path.exists(LETTERS_MODEL_PATH) and os.path.exists(LETTERS_META_PATH):
            try:
                model = keras.models.load_model(LETTERS_MODEL_PATH)
                with open(LETTERS_META_PATH, 'rb') as f:
                    meta = pickle.load(f)
                classes = meta.get('classes', [])
                print(f"✓ Letters model loaded: {len(classes)} classes")
                return model, classes
            except Exception as e:
                print(f"  ⚠️ Letters model failed: {e}")
        print("  ⚠️ No letters model found — Letters Mode disabled")
        return None, []

    def _go_intro(self):
        """الرجوع للـ Splash دايماً"""
        if self.live_page:
            self.live_page.stop()
        self.learn_page.stop()
        self.splash_page.reset()        # ← الأنيميشن يبدأ من أول
        self.stack.setCurrentIndex(0)   # splash

    def _go_learn(self):
        self.stack.setCurrentIndex(2)   # learn

    def _go_live(self):
        if self.live_page is None:
            self.live_page = LivePage(
                words_model     = self.words_model,
                words_metadata  = self.metadata,
                gesture_names   = self.gesture_names,
                use_motion      = self.use_motion,
                model_accuracy  = self.model_accuracy,
                letters_model   = self.letters_model,
                letters_classes = self.letters_classes,
                on_back         = self._go_intro
            )
            self.stack.addWidget(self.live_page)   # 3

        if self.letters_model is None:
            self.live_page.mode_btn.setEnabled(False)
            self.live_page.mode_btn.setToolTip("Letters model not found")

        self.stack.setCurrentIndex(3)   # live

    def closeEvent(self, event):
        tts_queue.put(None)
        if self.live_page:
            self.live_page.stop()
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