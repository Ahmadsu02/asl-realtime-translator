"""
ASL Real-time Detector - Modern UI
Using CustomTkinter for beautiful, modern interface
"""
import cv2
import numpy as np
import pickle
from collections import deque
import os
from PIL import Image, ImageTk, ImageDraw, ImageFont
import threading
import queue
from datetime import datetime
import time

# Text-to-Speech (offline)
import pyttsx3

# Try import customtkinter, fallback to tkinter
try:
    import customtkinter as ctk
    CTK_AVAILABLE = True
except ImportError:
    import tkinter as tk
    CTK_AVAILABLE = False
    print("⚠️  CustomTkinter not found. Install with: pip install customtkinter")

mp = None
keras = None


def lazy_import():
    global mp, keras
    if mp is None:
        import mediapipe as mp_module
        mp = mp_module
    if keras is None:
        from tensorflow import keras as keras_module
        keras = keras_module
    return mp, keras


# Configuration
MODEL_DIR = 'trained_models_ensemble/model_bigru'  # Using BiGRU (best model)
SEQUENCE_LENGTH = 30
CONFIDENCE_THRESHOLD = 0.7

mp_hands = None
mp_drawing = None
mp_styles = None


def init_mediapipe():
    global mp_hands, mp_drawing, mp_styles
    mp_module, _ = lazy_import()
    mp_hands = mp_module.solutions.hands
    mp_drawing = mp_module.solutions.drawing_utils
    mp_styles = mp_module.solutions.drawing_styles


# TTS Queue (offline)
tts_queue = queue.Queue()


def tts_worker():
    """Offline TTS worker thread - creates new engine for each utterance"""
    while True:
        try:
            text = tts_queue.get(timeout=1)
            if text is None:
                break

            # Create fresh engine for each speech
            try:
                # Method 1: Try pyttsx3
                engine = pyttsx3.init()
                engine.setProperty('rate', 160)  # Speed
                engine.setProperty('volume', 0.9)  # Volume

                # Try to set a good voice
                voices = engine.getProperty('voices')
                if len(voices) > 0:
                    engine.setProperty('voice', voices[0].id)

                # Speak
                engine.say(text)
                engine.runAndWait()

                # Important: Stop and delete engine
                engine.stop()
                del engine

            except Exception as e:
                # Method 2: Fallback to Windows SAPI (if on Windows)
                try:
                    import platform
                    if platform.system() == 'Windows':
                        import win32com.client
                        speaker = win32com.client.Dispatch("SAPI.SpVoice")
                        speaker.Speak(text)
                    else:
                        print(f"TTS not available: {e}")
                except:
                    print(f"TTS Error: {e}")

            tts_queue.task_done()

        except queue.Empty:
            continue
        except Exception as e:
            print(f"TTS Worker Error: {e}")


def speak(text):
    """Queue text for speech (non-blocking)"""
    try:
        # Clear old queued items (keep only latest)
        while tts_queue.qsize() > 0:
            try:
                tts_queue.get_nowait()
                tts_queue.task_done()
            except:
                break

        # Add new text
        tts_queue.put(text)

    except Exception as e:
        print(f"Speech queue error: {e}")


def load_model():
    """Load the best available model"""
    _, keras_module = lazy_import()

    # Try multiple model locations (in order of preference)
    model_paths_to_try = [
        # BiGRU from ensemble (best)
        ('trained_models_ensemble/model_bigru/model.keras', 'trained_models_ensemble/ensemble_metadata.pkl'),
        ('trained_models_ensemble/model_bigru/best_model.keras', 'trained_models_ensemble/ensemble_metadata.pkl'),

        # Improved model
        ('trained_model_improved/lstm_model.keras', 'trained_model_improved/metadata.pkl'),
        ('trained_model_improved/best_model.keras', 'trained_model_improved/metadata.pkl'),

        # Any ensemble model
        ('trained_models_ensemble/model_lstm/model.keras', 'trained_models_ensemble/ensemble_metadata.pkl'),
        ('trained_models_ensemble/model_cnn_lstm/model.keras', 'trained_models_ensemble/ensemble_metadata.pkl'),

        # Old model
        ('trained_model_two_hands/lstm_model.keras', 'trained_model_two_hands/metadata.pkl'),
        ('trained_model_two_hands/lstm_model.h5', 'trained_model_two_hands/metadata.pkl'),
    ]

    model = None
    metadata = None

    for model_path, metadata_path in model_paths_to_try:
        if os.path.exists(model_path):
            try:
                print(f"Loading model from: {model_path}")
                model = keras_module.models.load_model(model_path)

                # Load metadata if exists
                if os.path.exists(metadata_path):
                    with open(metadata_path, 'rb') as f:
                        metadata = pickle.load(f)

                print(f"✓ Model loaded successfully!")
                return model, metadata
            except Exception as e:
                print(f"Failed to load {model_path}: {e}")
                continue

    # If no model found, show helpful message
    print("\n" + "="*60)
    print("ERROR: No trained model found!")
    print("="*60)
    print("\nPlease train a model first using one of:")
    print("  1. python train_model_improved.py")
    print("  2. python train_ensemble.py")
    print("\nOr make sure one of these paths exists:")
    for path, _ in model_paths_to_try[:3]:
        print(f"  - {path}")
    print("="*60 + "\n")

    return None, None


def extract_landmarks(hand_landmarks):
    landmarks = []
    for landmark in hand_landmarks.landmark:
        landmarks.extend([landmark.x, landmark.y, landmark.z])
    return np.array(landmarks)


def normalize_landmarks(landmarks):
    landmarks = landmarks.reshape(-1, 3)
    wrist = landmarks[0]
    landmarks = landmarks - wrist
    distances = np.linalg.norm(landmarks, axis=1)
    max_dist = np.max(distances)
    if max_dist > 0:
        landmarks = landmarks / max_dist
    return landmarks.flatten()


def extract_two_hands_features(results):
    if not results.multi_hand_landmarks:
        return None

    features = []

    if len(results.multi_hand_landmarks) >= 2:
        left_hand = None
        right_hand = None

        for idx, hand_lm in enumerate(results.multi_hand_landmarks):
            hand_label = results.multi_handedness[idx].classification[0].label

            if hand_label == "Left":
                left_hand = hand_lm
            else:
                right_hand = hand_lm

        if left_hand and right_hand:
            left_features = extract_landmarks(left_hand)
            left_features = normalize_landmarks(left_features)

            right_features = extract_landmarks(right_hand)
            right_features = normalize_landmarks(right_features)

            features = np.concatenate([left_features, right_features])
        else:
            return None

    elif len(results.multi_hand_landmarks) == 1:
        hand_lm = results.multi_hand_landmarks[0]
        hand_features = extract_landmarks(hand_lm)
        hand_features = normalize_landmarks(hand_features)

        zeros = np.zeros(63)
        hand_label = results.multi_handedness[0].classification[0].label

        if hand_label == "Left":
            features = np.concatenate([hand_features, zeros])
        else:
            features = np.concatenate([zeros, hand_features])

    return features


def compute_motion_features(landmarks_buffer):
    if len(landmarks_buffer) < 2:
        return None

    landmarks_array = np.array(list(landmarks_buffer))

    velocity = np.zeros_like(landmarks_array)
    velocity[0] = np.zeros(126)
    for i in range(1, len(landmarks_array)):
        velocity[i] = landmarks_array[i] - landmarks_array[i-1]

    acceleration = np.zeros_like(velocity)
    acceleration[0] = np.zeros(126)
    for i in range(1, len(velocity)):
        acceleration[i] = velocity[i] - velocity[i-1]

    full_features = np.concatenate([landmarks_array, velocity, acceleration], axis=1)
    return full_features


def predict_gesture(landmarks_buffer, model, gesture_names, use_motion=True):
    if len(landmarks_buffer) < SEQUENCE_LENGTH:
        return "Detecting...", 0.0

    if use_motion:
        sequence_array = compute_motion_features(landmarks_buffer)
        if sequence_array is None:
            return "Detecting...", 0.0
    else:
        sequence_array = np.array(list(landmarks_buffer))

    sequence_array = sequence_array.reshape(1, SEQUENCE_LENGTH, -1)
    predictions = model.predict(sequence_array, verbose=0)[0]

    max_idx = np.argmax(predictions)
    confidence = predictions[max_idx]

    sorted_preds = np.sort(predictions)[::-1]
    top1 = sorted_preds[0]
    top2 = sorted_preds[1] if len(sorted_preds) > 1 else 0
    confidence_gap = top1 - top2

    if confidence < CONFIDENCE_THRESHOLD:
        return "Uncertain", confidence

    if confidence_gap < 0.15:
        return "Uncertain", confidence

    return gesture_names[max_idx], confidence


def create_gesture_icon(gesture_name, size=80):
    """Create a simple icon for gesture"""
    img = Image.new('RGBA', (size, size), (45, 45, 45, 255))
    draw = ImageDraw.Draw(img)

    # Draw circle background
    color_map = {
        'hello': (76, 175, 80),
        'thanks': (33, 150, 243),
        'yes': (76, 175, 80),
        'no': (244, 67, 54),
        'help': (255, 152, 0),
        'please': (156, 39, 176),
        'sorry': (255, 193, 7),
        'stop': (244, 67, 54),
        'iloveyou': (233, 30, 99),
        'good': (76, 175, 80)
    }

    color = color_map.get(gesture_name.lower(), (158, 158, 158))
    draw.ellipse([10, 10, size-10, size-10], fill=color)

    # Draw text
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except:
        font = ImageFont.load_default()

    # First letter
    letter = gesture_name[0].upper()
    bbox = draw.textbbox((0, 0), letter, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    position = ((size - text_width) // 2, (size - text_height) // 2 - 5)
    draw.text(position, letter, fill='white', font=font)

    return img


class ModernASLDetector:
    def __init__(self, root):
        self.root = root

        # Set theme
        if CTK_AVAILABLE:
            ctk.set_appearance_mode("dark")
            ctk.set_default_color_theme("blue")

        self.root.title("ASL Real-time Translator")
        self.root.geometry("1400x850")

        if not CTK_AVAILABLE:
            self.root.configure(bg='#1e1e1e')

        # Initialize
        init_mediapipe()

        # Load model
        self.model, self.metadata = load_model()
        if self.model is None:
            self.show_error("No trained model found!\n\nPlease run train_model_improved.py or train_ensemble.py first.")
            return

        # Extract metadata safely
        if self.metadata:
            self.gesture_names = self.metadata.get('gesture_names', [])
            input_shape = self.metadata.get('input_shape', [0, 378])
            self.use_motion = input_shape[1] > 126 if len(input_shape) > 1 else True

            # Get accuracy (try different keys)
            test_acc = self.metadata.get('test_accuracies', {})
            if isinstance(test_acc, dict):
                self.model_accuracy = test_acc.get('BiGRU', test_acc.get('test_accuracy', 0))
            else:
                self.model_accuracy = self.metadata.get('test_accuracy', 0)
        else:
            # Default values if no metadata
            self.gesture_names = ['hello', 'thanks', 'yes', 'no', 'help', 'please', 'sorry', 'stop', 'iloveyou', 'good']
            self.use_motion = True
            self.model_accuracy = 0.0

        if not self.gesture_names:
            self.show_error("Invalid model metadata!")
            return

        # State
        self.landmarks_buffer = deque(maxlen=SEQUENCE_LENGTH)
        self.current_gesture = "No hand"
        self.current_confidence = 0.0
        self.prev_gesture = None
        self.prediction_history = deque(maxlen=5)
        self.detection_history = deque(maxlen=10)

        # Settings
        self.show_landmarks = False
        self.tts_enabled = True
        self.is_paused = False

        # Stats
        self.session_start = datetime.now()
        self.total_detections = 0
        self.gesture_counts = {g: 0 for g in self.gesture_names}

        # Camera
        self.cap = cv2.VideoCapture(1)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            self.show_error("Cannot open camera!")
            return

        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )

        # Gesture icons
        self.gesture_icons = {}
        for gesture in self.gesture_names:
            icon = create_gesture_icon(gesture)
            self.gesture_icons[gesture] = ImageTk.PhotoImage(icon)

        # FPS calculation
        self.fps = 0
        self.fps_counter = 0
        self.fps_start_time = time.time()

        self.setup_ui()
        self.update_frame()

    def show_error(self, message):
        """Show error message and exit gracefully"""
        print(f"\n❌ ERROR: {message}\n")

        if CTK_AVAILABLE:
            try:
                error_window = ctk.CTkToplevel(self.root)
                error_window.title("Error")
                error_window.geometry("400x150")

                ctk.CTkLabel(
                    error_window,
                    text="❌ " + message,
                    font=ctk.CTkFont(size=14)
                ).pack(padx=20, pady=20)

                ctk.CTkButton(
                    error_window,
                    text="OK",
                    command=lambda: [error_window.destroy(), self.root.destroy()]
                ).pack(pady=10)

                # Wait for user to close
                error_window.wait_window()
            except:
                pass
        else:
            try:
                import tkinter.messagebox as mb
                mb.showerror("Error", message)
            except:
                pass

        # Force destroy
        try:
            self.root.quit()
            self.root.destroy()
        except:
            pass

    def setup_ui(self):
        if CTK_AVAILABLE:
            self.setup_ui_ctk()
        else:
            self.setup_ui_tk()

    def setup_ui_ctk(self):
        """Modern UI with CustomTkinter"""
        # Main container
        main_container = ctk.CTkFrame(self.root)
        main_container.pack(fill="both", expand=True, padx=10, pady=10)

        # Top bar
        top_bar = ctk.CTkFrame(main_container, height=60, fg_color="#1a1a1a")
        top_bar.pack(fill="x", padx=5, pady=(5, 10))
        top_bar.pack_propagate(False)

        title_label = ctk.CTkLabel(
            top_bar,
            text="🎥 ASL Real-time Translator",
            font=ctk.CTkFont(size=24, weight="bold")
        )
        title_label.pack(side="left", padx=20, pady=10)

        model_info = ctk.CTkLabel(
            top_bar,
            text=f"Model: BiGRU | Accuracy: {self.model_accuracy*100:.1f}%",
            font=ctk.CTkFont(size=12),
            text_color="#888888"
        )
        model_info.pack(side="right", padx=20)

        # Main content area
        content_frame = ctk.CTkFrame(main_container)
        content_frame.pack(fill="both", expand=True, padx=5, pady=5)

        # Left side - Video
        left_panel = ctk.CTkFrame(content_frame)
        left_panel.pack(side="left", fill="both", expand=True, padx=(0, 5))

        self.video_label = ctk.CTkLabel(left_panel, text="")
        self.video_label.pack(fill="both", expand=True, padx=10, pady=10)

        # History panel below video
        history_frame = ctk.CTkFrame(left_panel, height=150)
        history_frame.pack(fill="x", padx=10, pady=(0, 10))
        history_frame.pack_propagate(False)

        history_title = ctk.CTkLabel(
            history_frame,
            text="📜 Translation History",
            font=ctk.CTkFont(size=14, weight="bold")
        )
        history_title.pack(anchor="w", padx=10, pady=(10, 5))

        self.history_text = ctk.CTkTextbox(history_frame, height=100)
        self.history_text.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        # Right side - Detection panel
        right_panel = ctk.CTkFrame(content_frame, width=350)
        right_panel.pack(side="right", fill="y", padx=(5, 0))
        right_panel.pack_propagate(False)

        # Detection card
        detection_card = ctk.CTkFrame(right_panel)
        detection_card.pack(fill="x", padx=10, pady=10)

        card_title = ctk.CTkLabel(
            detection_card,
            text="Current Detection",
            font=ctk.CTkFont(size=16, weight="bold")
        )
        card_title.pack(pady=(15, 10))

        # Icon
        self.icon_label = ctk.CTkLabel(detection_card, text="")
        self.icon_label.pack(pady=10)

        # Gesture name
        self.gesture_label = ctk.CTkLabel(
            detection_card,
            text="No hand",
            font=ctk.CTkFont(size=28, weight="bold"),
            text_color="#4CAF50"
        )
        self.gesture_label.pack(pady=5)

        # Confidence
        self.confidence_label = ctk.CTkLabel(
            detection_card,
            text="Confidence: 0%",
            font=ctk.CTkFont(size=14),
            text_color="#888888"
        )
        self.confidence_label.pack(pady=5)

        # Progress bar
        self.progress = ctk.CTkProgressBar(detection_card, width=300)
        self.progress.pack(pady=15)
        self.progress.set(0)

        self.buffer_label = ctk.CTkLabel(
            detection_card,
            text=f"Buffer: 0/{SEQUENCE_LENGTH}",
            font=ctk.CTkFont(size=12),
            text_color="#666666"
        )
        self.buffer_label.pack(pady=(0, 15))

        # Controls
        controls_frame = ctk.CTkFrame(right_panel)
        controls_frame.pack(fill="x", padx=10, pady=10)

        controls_title = ctk.CTkLabel(
            controls_frame,
            text="Controls",
            font=ctk.CTkFont(size=16, weight="bold")
        )
        controls_title.pack(pady=(15, 10))

        # TTS toggle
        self.tts_switch = ctk.CTkSwitch(
            controls_frame,
            text="🔊 Text-to-Speech",
            command=self.toggle_tts
        )
        self.tts_switch.pack(pady=5, padx=20, anchor="w")
        self.tts_switch.select()

        # Landmarks toggle
        self.landmarks_switch = ctk.CTkSwitch(
            controls_frame,
            text="👁️ Show Landmarks",
            command=self.toggle_landmarks
        )
        self.landmarks_switch.pack(pady=5, padx=20, anchor="w")

        # Pause button
        self.pause_button = ctk.CTkButton(
            controls_frame,
            text="⏸️ Pause",
            command=self.toggle_pause,
            width=200
        )
        self.pause_button.pack(pady=10)

        # Clear history button
        clear_btn = ctk.CTkButton(
            controls_frame,
            text="🗑️ Clear History",
            command=self.clear_history,
            width=200,
            fg_color="#d32f2f",
            hover_color="#b71c1c"
        )
        clear_btn.pack(pady=5)

        # Stats
        stats_frame = ctk.CTkFrame(right_panel)
        stats_frame.pack(fill="x", padx=10, pady=10)

        stats_title = ctk.CTkLabel(
            stats_frame,
            text="📊 Session Stats",
            font=ctk.CTkFont(size=16, weight="bold")
        )
        stats_title.pack(pady=(15, 10))

        self.stats_label = ctk.CTkLabel(
            stats_frame,
            text="Detections: 0\nSession: 00:00",
            font=ctk.CTkFont(size=12),
            justify="left"
        )
        self.stats_label.pack(pady=(0, 15), padx=15)

        # Bottom status bar
        status_bar = ctk.CTkFrame(main_container, height=30, fg_color="#1a1a1a")
        status_bar.pack(fill="x", padx=5, pady=(10, 5))
        status_bar.pack_propagate(False)

        self.fps_label = ctk.CTkLabel(
            status_bar,
            text="FPS: 0",
            font=ctk.CTkFont(size=11),
            text_color="#888888"
        )
        self.fps_label.pack(side="left", padx=15)

        self.status_label = ctk.CTkLabel(
            status_bar,
            text="🟢 Ready",
            font=ctk.CTkFont(size=11),
            text_color="#4CAF50"
        )
        self.status_label.pack(side="right", padx=15)

    def setup_ui_tk(self):
        """Fallback to basic Tkinter if CustomTkinter not available"""
        import tkinter as tk
        from tkinter import ttk

        # Similar layout but with basic tkinter
        # (Simplified version)
        self.video_label = tk.Label(self.root, bg='#1a1a1a')
        self.video_label.pack(fill="both", expand=True, padx=10, pady=10)

        control_frame = tk.Frame(self.root, bg='#2d2d2d')
        control_frame.pack(fill="x", padx=10, pady=10)

        self.gesture_label = tk.Label(
            control_frame,
            text="No hand",
            font=("Arial", 20, "bold"),
            bg='#2d2d2d',
            fg='#4CAF50'
        )
        self.gesture_label.pack(pady=10)

        self.confidence_label = tk.Label(
            control_frame,
            text="Confidence: 0%",
            font=("Arial", 12),
            bg='#2d2d2d',
            fg='#888888'
        )
        self.confidence_label.pack()

    def toggle_tts(self):
        self.tts_enabled = not self.tts_enabled

    def toggle_landmarks(self):
        self.show_landmarks = not self.show_landmarks

    def toggle_pause(self):
        self.is_paused = not self.is_paused
        if CTK_AVAILABLE:
            self.pause_button.configure(
                text="▶️ Resume" if self.is_paused else "⏸️ Pause"
            )

    def clear_history(self):
        if CTK_AVAILABLE:
            self.history_text.delete("1.0", "end")
        self.detection_history.clear()

    def add_to_history(self, gesture):
        timestamp = datetime.now().strftime("%H:%M:%S")
        entry = f"• {gesture} ({timestamp})\n"

        self.detection_history.append((gesture, timestamp))

        if CTK_AVAILABLE:
            self.history_text.insert("1.0", entry)
            # Keep only last 10 entries visible
            lines = int(self.history_text.index('end-1c').split('.')[0])
            if lines > 11:
                self.history_text.delete(f"{lines-1}.0", "end")

    def smooth_prediction(self, gesture, confidence):
        self.prediction_history.append((gesture, confidence))

        if len(self.prediction_history) < 3:
            return gesture, confidence

        recent_gestures = [g for g, c in self.prediction_history]
        most_common = max(set(recent_gestures), key=recent_gestures.count)

        confidences = [c for g, c in self.prediction_history if g == most_common]
        avg_confidence = np.mean(confidences)

        return most_common, avg_confidence

    def update_stats(self):
        elapsed = datetime.now() - self.session_start
        hours, remainder = divmod(int(elapsed.total_seconds()), 3600)
        minutes, seconds = divmod(remainder, 60)
        time_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"

        if CTK_AVAILABLE:
            stats_text = f"Detections: {self.total_detections}\n"
            stats_text += f"Session: {time_str}"

            # Most used gesture
            if self.total_detections > 0:
                most_used = max(self.gesture_counts.items(), key=lambda x: x[1])
                if most_used[1] > 0:
                    stats_text += f"\nMost used: {most_used[0]} ({most_used[1]})"

            self.stats_label.configure(text=stats_text)

    def update_fps(self):
        self.fps_counter += 1
        elapsed = time.time() - self.fps_start_time

        if elapsed > 1.0:
            self.fps = self.fps_counter / elapsed
            self.fps_counter = 0
            self.fps_start_time = time.time()

            if CTK_AVAILABLE:
                self.fps_label.configure(text=f"FPS: {self.fps:.1f}")

    def update_frame(self):
        if self.is_paused:
            self.root.after(100, self.update_frame)
            return

        ret, frame = self.cap.read()
        if not ret:
            self.root.after(10, self.update_frame)
            return

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            if self.show_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style()
                    )

            features = extract_two_hands_features(results)

            if features is not None:
                self.landmarks_buffer.append(features)

                raw_gesture, raw_confidence = predict_gesture(
                    self.landmarks_buffer, self.model, self.gesture_names,
                    use_motion=self.use_motion
                )

                self.current_gesture, self.current_confidence = self.smooth_prediction(
                    raw_gesture, raw_confidence
                )

                if (self.current_gesture not in ["No hand", "Detecting...", "Uncertain"] and
                        self.current_gesture != self.prev_gesture):
                    if self.tts_enabled:
                        speak(self.current_gesture)

                    self.add_to_history(self.current_gesture)
                    self.total_detections += 1
                    self.gesture_counts[self.current_gesture] += 1
                    self.prev_gesture = self.current_gesture
            else:
                self.landmarks_buffer.clear()
                self.current_gesture = "Detecting..."
                self.current_confidence = 0.0
        else:
            self.landmarks_buffer.clear()
            self.prediction_history.clear()
            self.current_gesture = "No hand"
            self.current_confidence = 0.0
            self.prev_gesture = None

        self.update_ui_labels()
        self.update_stats()
        self.update_fps()

        # Display video
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb_frame)
        img = img.resize((900, 675), Image.Resampling.LANCZOS)
        imgtk = ImageTk.PhotoImage(image=img)

        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        self.root.after(10, self.update_frame)

    def update_ui_labels(self):
        # Update icon
        if self.current_gesture in self.gesture_icons:
            self.icon_label.configure(image=self.gesture_icons[self.current_gesture])

        # Update gesture label
        if self.current_gesture not in ["No hand", "Detecting...", "Uncertain"]:
            color = '#4CAF50'
            self.gesture_label.configure(text=self.current_gesture, text_color=color)
            self.confidence_label.configure(
                text=f"Confidence: {self.current_confidence:.0%}",
                text_color='#ffffff'
            )
        elif self.current_gesture == "Uncertain":
            self.gesture_label.configure(text="Uncertain", text_color='#FF9800')
            self.confidence_label.configure(
                text=f"Confidence: {self.current_confidence:.0%}",
                text_color='#888888'
            )
        elif self.current_gesture == "Detecting...":
            self.gesture_label.configure(text="Detecting...", text_color='#2196F3')
            self.confidence_label.configure(text="Please hold...", text_color='#888888')
        else:
            self.gesture_label.configure(text="No hand", text_color='#F44336')
            self.confidence_label.configure(text="Confidence: 0%", text_color='#888888')

        # Update progress
        buffer_size = len(self.landmarks_buffer)
        if CTK_AVAILABLE:
            self.progress.set(buffer_size / SEQUENCE_LENGTH)
            self.buffer_label.configure(text=f"Buffer: {buffer_size}/{SEQUENCE_LENGTH}")

    def on_close(self):
        tts_queue.put(None)
        self.cap.release()
        self.hands.close()
        self.root.destroy()


def main():
    # Start TTS thread
    tts_thread = threading.Thread(target=tts_worker, daemon=True)
    tts_thread.start()

    # Create UI
    if CTK_AVAILABLE:
        root = ctk.CTk()
    else:
        import tkinter as tk
        root = tk.Tk()

    try:
        app = ModernASLDetector(root)

        # Only set protocol if app initialized successfully
        if hasattr(app, 'model') and app.model is not None:
            root.protocol("WM_DELETE_WINDOW", app.on_close)
            root.mainloop()
        else:
            # App failed to initialize
            print("\nApplication failed to start. Please check the errors above.")
            try:
                root.destroy()
            except:
                pass
    except Exception as e:
        print(f"\nFatal error: {e}")
        import traceback
        traceback.print_exc()
        try:
            root.destroy()
        except:
            pass


if __name__ == '__main__':
    main()