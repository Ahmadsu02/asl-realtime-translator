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


def process_video(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return None

    all_features = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        features = extract_two_hands_features(results)

        if features is not None:
            all_features.append(features)

    cap.release()

    if len(all_features) < SEQUENCE_LENGTH:
        return None

    if len(all_features) > SEQUENCE_LENGTH:
        indices = np.linspace(0, len(all_features) - 1, SEQUENCE_LENGTH, dtype=int)
        all_features = [all_features[i] for i in indices]

    sequence = np.array(all_features)

    return sequence


def process_all_videos():
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    sequences = []
    labels = []

    print('\n' + '=' * 60)
    print('Processing Videos (Two Hands Support)')
    print('=' * 60 + '\n')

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

            sequence = process_video(video_path)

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
    print(f'Labels shape: {labels.shape}')
    print('=' * 60 + '\n')

    data = {
        'sequences': sequences,
        'labels': labels,
        'gesture_names': available_gestures,
        'sequence_length': SEQUENCE_LENGTH,
        'two_hands': True
    }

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
    sequences, labels = process_all_videos()
    hands.close()