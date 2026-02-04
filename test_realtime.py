import cv2
import numpy as np
import pickle
from collections import deque
import os
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import threading
import queue
from gtts import gTTS
import pygame
import tempfile

pygame.mixer.init()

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


MODEL_DIR = 'trained_model_two_hands'
SEQUENCE_LENGTH = 30
CONFIDENCE_THRESHOLD = 0.7
TWO_HANDS_MODE = True

mp_hands = None
mp_drawing = None
mp_styles = None


def init_mediapipe():
    global mp_hands, mp_drawing, mp_styles
    mp_module, _ = lazy_import()
    mp_hands = mp_module.solutions.hands
    mp_drawing = mp_module.solutions.drawing_utils
    mp_styles = mp_module.solutions.drawing_styles


tts_queue = queue.Queue()


def tts_worker():
    while True:
        try:
            text = tts_queue.get(timeout=1)
            if text is None:
                break

            tts = gTTS(text=text, lang='en', slow=False)

            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as f:
                temp_file = f.name
                tts.save(temp_file)

            pygame.mixer.music.load(temp_file)
            pygame.mixer.music.play()

            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)

            try:
                os.unlink(temp_file)
            except:
                pass

            tts_queue.task_done()

        except queue.Empty:
            continue
        except Exception as e:
            print(f"TTS Error: {e}")


def speak(text):
    try:
        while tts_queue.qsize() > 1:
            try:
                tts_queue.get_nowait()
            except:
                break
        tts_queue.put(text)
    except Exception as e:
        print(f"Speech error: {e}")


def load_model_and_metadata():
    _, keras_module = lazy_import()

    model_path = os.path.join(MODEL_DIR, 'lstm_model.keras')
    if not os.path.exists(model_path):
        model_path = os.path.join(MODEL_DIR, 'lstm_model.h5')

    metadata_path = os.path.join(MODEL_DIR, 'metadata.pkl')

    if not os.path.exists(model_path) or not os.path.exists(metadata_path):
        return None, None

    model = keras_module.models.load_model(model_path)

    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)

    return model, metadata


def extract_landmarks(hand_landmarks):
    landmarks = []
    for landmark in hand_landmarks.landmark:
        landmarks.extend([landmark.x, landmark.y, landmark.z])
    return np.array(landmarks)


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


def normalize_landmarks(landmarks):
    landmarks = landmarks.reshape(-1, 3)
    wrist = landmarks[0]
    landmarks = landmarks - wrist
    distances = np.linalg.norm(landmarks, axis=1)
    max_dist = np.max(distances)
    if max_dist > 0:
        landmarks = landmarks / max_dist
    return landmarks.flatten()


def predict_gesture(sequence, model, gesture_names):
    if len(sequence) < SEQUENCE_LENGTH:
        return "Detecting...", 0.0

    sequence_array = np.array(list(sequence))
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

    if confidence_gap < 0.2:
        return "Uncertain", confidence

    return gesture_names[max_idx], confidence


class ASLDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("ASL Real-time Detector")
        self.root.geometry("1200x700")
        self.root.configure(bg='#2b2b2b')

        init_mediapipe()

        self.model, self.metadata = load_model_and_metadata()
        if self.model is None:
            tk.messagebox.showerror("Error", "Model not found!")
            self.root.destroy()
            return

        self.gesture_names = self.metadata['gesture_names']
        self.sequence = deque(maxlen=SEQUENCE_LENGTH)

        self.cap = cv2.VideoCapture(1)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            tk.messagebox.showerror("Error", "Cannot open camera!")
            self.root.destroy()
            return

        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )

        self.current_gesture = "No hand"
        self.current_confidence = 0.0
        self.prev_gesture = None
        self.show_landmarks = tk.BooleanVar(value=False)

        self.setup_gui()
        self.update_frame()

    def setup_gui(self):
        main_frame = tk.Frame(self.root, bg='#2b2b2b')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        left_frame = tk.Frame(main_frame, bg='#2b2b2b')
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.video_label = tk.Label(left_frame, bg='#1a1a1a')
        self.video_label.pack(fill=tk.BOTH, expand=True)

        right_frame = tk.Frame(main_frame, bg='#363636', width=300)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(10, 0))
        right_frame.pack_propagate(False)

        title_label = tk.Label(
            right_frame,
            text="ASL Detector",
            font=("Arial", 20, "bold"),
            bg='#363636',
            fg='#00ff00'
        )
        title_label.pack(pady=(20, 10))

        info_frame = tk.Frame(right_frame, bg='#2b2b2b', relief=tk.GROOVE, bd=2)
        info_frame.pack(fill=tk.X, padx=10, pady=10)

        tk.Label(
            info_frame,
            text="Model Info:",
            font=("Arial", 12, "bold"),
            bg='#2b2b2b',
            fg='#ffffff'
        ).pack(anchor=tk.W, padx=10, pady=(10, 5))

        tk.Label(
            info_frame,
            text=f"Gestures: {', '.join(self.gesture_names)}",
            font=("Arial", 9),
            bg='#2b2b2b',
            fg='#cccccc',
            wraplength=260,
            justify=tk.LEFT
        ).pack(anchor=tk.W, padx=10, pady=5)

        tk.Label(
            info_frame,
            text=f"Accuracy: {self.metadata['test_accuracy']:.1%}",
            font=("Arial", 9),
            bg='#2b2b2b',
            fg='#cccccc'
        ).pack(anchor=tk.W, padx=10, pady=(5, 10))

        detection_frame = tk.Frame(right_frame, bg='#2b2b2b', relief=tk.GROOVE, bd=2)
        detection_frame.pack(fill=tk.X, padx=10, pady=10)

        tk.Label(
            detection_frame,
            text="Current Detection:",
            font=("Arial", 12, "bold"),
            bg='#2b2b2b',
            fg='#ffffff'
        ).pack(pady=(10, 5))

        self.gesture_label = tk.Label(
            detection_frame,
            text="No hand",
            font=("Arial", 24, "bold"),
            bg='#2b2b2b',
            fg='#00ff00'
        )
        self.gesture_label.pack(pady=10)

        self.confidence_label = tk.Label(
            detection_frame,
            text="Confidence: 0%",
            font=("Arial", 11),
            bg='#2b2b2b',
            fg='#cccccc'
        )
        self.confidence_label.pack(pady=(0, 10))

        self.progress = ttk.Progressbar(
            detection_frame,
            length=260,
            mode='determinate',
            maximum=SEQUENCE_LENGTH
        )
        self.progress.pack(pady=(5, 10))

        self.buffer_label = tk.Label(
            detection_frame,
            text=f"Buffer: 0/{SEQUENCE_LENGTH}",
            font=("Arial", 9),
            bg='#2b2b2b',
            fg='#cccccc'
        )
        self.buffer_label.pack(pady=(0, 10))

        settings_frame = tk.Frame(right_frame, bg='#2b2b2b', relief=tk.GROOVE, bd=2)
        settings_frame.pack(fill=tk.X, padx=10, pady=10)

        tk.Label(
            settings_frame,
            text="Settings:",
            font=("Arial", 12, "bold"),
            bg='#2b2b2b',
            fg='#ffffff'
        ).pack(anchor=tk.W, padx=10, pady=(10, 5))

        landmarks_check = tk.Checkbutton(
            settings_frame,
            text="Show Hand Landmarks",
            variable=self.show_landmarks,
            font=("Arial", 10),
            bg='#2b2b2b',
            fg='#cccccc',
            selectcolor='#1a1a1a',
            activebackground='#2b2b2b',
            activeforeground='#ffffff'
        )
        landmarks_check.pack(anchor=tk.W, padx=10, pady=5)

        tk.Label(
            settings_frame,
            text="TTS: Enabled",
            font=("Arial", 10),
            bg='#2b2b2b',
            fg='#00ff00'
        ).pack(anchor=tk.W, padx=10, pady=(5, 10))

        quit_btn = tk.Button(
            right_frame,
            text="Quit",
            font=("Arial", 12, "bold"),
            bg='#ff4444',
            fg='#ffffff',
            activebackground='#cc0000',
            command=self.on_close,
            cursor='hand2',
            relief=tk.FLAT,
            padx=20,
            pady=10
        )
        quit_btn.pack(pady=20)

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            self.root.after(10, self.update_frame)
            return

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            if self.show_landmarks.get():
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
                self.sequence.append(features)

                self.current_gesture, self.current_confidence = predict_gesture(
                    self.sequence, self.model, self.gesture_names
                )

                if (self.current_gesture not in ["No hand", "Detecting...", "Uncertain"] and
                        self.current_gesture != self.prev_gesture):
                    speak(self.current_gesture)
                    self.prev_gesture = self.current_gesture
            else:
                self.sequence.clear()
                self.current_gesture = "Detecting..."
                self.current_confidence = 0.0
        else:
            self.sequence.clear()
            self.current_gesture = "No hand"
            self.current_confidence = 0.0
            self.prev_gesture = None

        self.update_gui_labels()

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb_frame)
        img = img.resize((800, 600), Image.Resampling.LANCZOS)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        self.root.after(10, self.update_frame)

    def update_gui_labels(self):
        if self.current_gesture not in ["No hand", "Detecting...", "Uncertain"]:
            color = '#00ff00'
            self.gesture_label.config(text=self.current_gesture, fg=color)
            self.confidence_label.config(
                text=f"Confidence: {self.current_confidence:.1%}",
                fg='#ffffff'
            )
        elif self.current_gesture == "Uncertain":
            self.gesture_label.config(text="Uncertain", fg='#ffaa00')
            self.confidence_label.config(
                text=f"Confidence: {self.current_confidence:.1%}",
                fg='#cccccc'
            )
        elif self.current_gesture == "Detecting...":
            self.gesture_label.config(text="Detecting...", fg='#00aaff')
            self.confidence_label.config(text="Please hold...", fg='#cccccc')
        else:
            self.gesture_label.config(text="No hand", fg='#ff4444')
            self.confidence_label.config(text="Confidence: 0%", fg='#cccccc')

        buffer_size = len(self.sequence)
        self.progress['value'] = buffer_size
        self.buffer_label.config(text=f"Buffer: {buffer_size}/{SEQUENCE_LENGTH}")

    def on_close(self):
        tts_queue.put(None)
        self.cap.release()
        self.hands.close()
        pygame.mixer.quit()
        self.root.destroy()


def main():
    tts_thread = threading.Thread(target=tts_worker, daemon=True)
    tts_thread.start()

    root = tk.Tk()
    app = ASLDetectorGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()


if __name__ == '__main__':
    main()