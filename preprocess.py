import cv2
import mediapipe as mp
import numpy as np
import pickle
import os
from tqdm import tqdm

RAW_DIR = 'raw_videos'
PROCESSED_DIR = 'processed_data'
SEQUENCE_LENGTH = 30
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.5

GESTURES = ['hello', 'thanks', 'yes', 'no', 'help', 'please', 'sorry', 'stop', 'iloveyou', 'good']

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=MIN_DETECTION_CONFIDENCE,
    min_tracking_confidence=MIN_TRACKING_CONFIDENCE
)


def extract_landmarks(hand_landmarks):
    """استخراج landmarks من يد واحدة"""
    landmarks = []
    for landmark in hand_landmarks.landmark:
        landmarks.extend([landmark.x, landmark.y, landmark.z])
    return np.array(landmarks)


def normalize_landmarks(landmarks):
    """تطبيع landmarks نسبة للمعصم"""
    landmarks = landmarks.reshape(-1, 3)
    wrist = landmarks[0]
    landmarks = landmarks - wrist
    distances = np.linalg.norm(landmarks, axis=1)
    max_dist = np.max(distances)
    if max_dist > 0:
        landmarks = landmarks / max_dist
    return landmarks.flatten()


def extract_two_hands_features(results):
    """استخراج features من يدين مع دعم يد واحدة"""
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


def compute_velocity(landmarks_sequence):
    """
    حساب السرعة (velocity) - الفرق بين frames متتالية

    Args:
        landmarks_sequence: array بحجم (num_frames, 126)

    Returns:
        velocity: array بحجم (num_frames, 126)
    """
    velocity = np.zeros_like(landmarks_sequence)

    # الـ frame الأول velocity = 0
    velocity[0] = np.zeros(landmarks_sequence.shape[1])

    # باقي الـ frames
    for i in range(1, len(landmarks_sequence)):
        velocity[i] = landmarks_sequence[i] - landmarks_sequence[i - 1]

    return velocity


def compute_acceleration(velocity_sequence):
    """
    حساب التسارع (acceleration) - الفرق في السرعة

    Args:
        velocity_sequence: array بحجم (num_frames, 126)

    Returns:
        acceleration: array بحجم (num_frames, 126)
    """
    acceleration = np.zeros_like(velocity_sequence)

    # الـ frame الأول acceleration = 0
    acceleration[0] = np.zeros(velocity_sequence.shape[1])

    # باقي الـ frames
    for i in range(1, len(velocity_sequence)):
        acceleration[i] = velocity_sequence[i] - velocity_sequence[i - 1]

    return acceleration


def process_video(video_path, include_motion=True):
    """
    معالجة فيديو واحد واستخراج features

    Args:
        video_path: مسار الفيديو
        include_motion: إضافة velocity & acceleration

    Returns:
        sequence: array بحجم (30, features_dim)
    """
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return None

    all_landmarks = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        features = extract_two_hands_features(results)

        if features is not None:
            all_landmarks.append(features)

    cap.release()

    # التحقق من عدد الـ frames
    if len(all_landmarks) < SEQUENCE_LENGTH:
        return None

    # Resampling لـ 30 frame
    if len(all_landmarks) > SEQUENCE_LENGTH:
        indices = np.linspace(0, len(all_landmarks) - 1, SEQUENCE_LENGTH, dtype=int)
        all_landmarks = [all_landmarks[i] for i in indices]

    landmarks_sequence = np.array(all_landmarks)  # (30, 126)

    if include_motion:
        # حساب velocity و acceleration
        velocity = compute_velocity(landmarks_sequence)
        acceleration = compute_acceleration(landmarks_sequence)

        # دمج كل الـ features
        # landmarks (126) + velocity (126) + acceleration (126) = 378 features
        sequence = np.concatenate([landmarks_sequence, velocity, acceleration], axis=1)
    else:
        sequence = landmarks_sequence

    return sequence


def process_all_videos(include_motion=True):
    """
    معالجة كل الفيديوهات

    Args:
        include_motion: إضافة velocity & acceleration features
    """
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    sequences = []
    labels = []

    print('\n' + '=' * 60)
    if include_motion:
        print('Processing Videos (Two Hands + Motion Features)')
    else:
        print('Processing Videos (Two Hands Only)')
    print('=' * 60 + '\n')

    # البحث عن الإيماءات المتوفرة
    available_gestures = []
    for gesture in GESTURES:
        gesture_path = os.path.join(RAW_DIR, gesture)
        if os.path.exists(gesture_path):
            video_files = [f for f in os.listdir(gesture_path) if f.endswith('.mp4')]
            if len(video_files) > 0:
                available_gestures.append(gesture)

    if len(available_gestures) == 0:
        print('Error: No videos found!')
        return None, None

    print(f'Available gestures: {available_gestures}\n')

    for gesture_idx, gesture in enumerate(available_gestures):
        gesture_path = os.path.join(RAW_DIR, gesture)
        video_files = [f for f in os.listdir(gesture_path) if f.endswith('.mp4')]

        print(f'Processing {gesture}: {len(video_files)} videos')

        success_count = 0

        for video_file in tqdm(video_files, desc=gesture):
            video_path = os.path.join(gesture_path, video_file)

            sequence = process_video(video_path, include_motion=include_motion)

            if sequence is not None:
                sequences.append(sequence)
                labels.append(gesture_idx)
                success_count += 1

        print(f'  ✓ Successfully processed: {success_count}/{len(video_files)}\n')

    sequences = np.array(sequences)
    labels = np.array(labels)

    print('=' * 60)
    print(f'Total sequences: {len(sequences)}')
    print(f'Sequence shape: {sequences.shape}')
    print(f'Features per frame: {sequences.shape[2]}')
    if include_motion:
        print(f'  - Landmarks: 126')
        print(f'  - Velocity: 126')
        print(f'  - Acceleration: 126')
        print(f'  - Total: 378')
    print(f'Labels shape: {labels.shape}')
    print('=' * 60 + '\n')

    # حفظ البيانات
    data = {
        'sequences': sequences,
        'labels': labels,
        'gesture_names': available_gestures,
        'sequence_length': SEQUENCE_LENGTH,
        'two_hands': True,
        'include_motion': include_motion,
        'feature_dim': sequences.shape[2]
    }

    if include_motion:
        output_file = os.path.join(PROCESSED_DIR, 'dataset_motion_features.pkl')
    else:
        output_file = os.path.join(PROCESSED_DIR, 'dataset_two_hands.pkl')

    with open(output_file, 'wb') as f:
        pickle.dump(data, f)

    print(f'✓ Saved to: {output_file}')

    print('\nGesture distribution:')
    for i, gesture in enumerate(available_gestures):
        count = np.sum(labels == i)
        print(f'  {gesture:15s}: {count:4d} samples')

    return sequences, labels


if __name__ == '__main__':
    sequences, labels = process_all_videos(include_motion=True)
    hands.close()