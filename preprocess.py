import cv2
import mediapipe as mp
import numpy as np
import pickle
import os
from tqdm import tqdm

# ─────────────────────────────────────────────
# الإعدادات الأساسية
# ─────────────────────────────────────────────
RAW_DIR        = 'raw_videos'
PROCESSED_DIR  = 'processed_data'
CACHE_FILE     = os.path.join(PROCESSED_DIR, 'processed_cache.pkl')
SEQUENCE_LENGTH             = 30
MIN_DETECTION_CONFIDENCE    = 0.7
MIN_TRACKING_CONFIDENCE     = 0.5

GESTURES = ['hello', 'thanks', 'yes', 'no', 'help', 'please', 'sorry',
            'stop', 'loveyou', 'good', 'I', 'father', 'mother',
            'want', 'what', 'cat','more', 'goto','sign','done']

# ─────────────────────────────────────────────
# إعداد MediaPipe
# ─────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands    = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=MIN_DETECTION_CONFIDENCE,
    min_tracking_confidence=MIN_TRACKING_CONFIDENCE
)


# ─────────────────────────────────────────────
# نظام الـ Cache
# ─────────────────────────────────────────────

def load_cache():
    """
    تحميل الـ cache من الديسك
    - لو ما في cache بيرجع dictionary فاضي
    - بيتحقق تلقائياً من الفيديوهات المحذوفة ويزيلها
    """
    if not os.path.exists(CACHE_FILE):
        print('  ℹ️  لا يوجد cache — سيتم إنشاؤه من الصفر')
        return {}

    with open(CACHE_FILE, 'rb') as f:
        cache = pickle.load(f)

    # حذف الـ entries اللي الفيديو تبعها انمسح من الديسك
    original_size = len(cache)
    cache = {path: seq for path, seq in cache.items()
             if os.path.exists(path)}
    removed = original_size - len(cache)

    if removed > 0:
        print(f'  ⚠️  تم حذف {removed} فيديو منتهي من الـ cache')

    print(f'  ✓ تم تحميل الـ cache — {len(cache)} فيديو معالج مسبقاً')
    return cache


def save_cache(cache):
    """حفظ الـ cache على الديسك"""
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    with open(CACHE_FILE, 'wb') as f:
        pickle.dump(cache, f)


# ─────────────────────────────────────────────
# استخراج الـ Landmarks
# ─────────────────────────────────────────────

def extract_landmarks(hand_landmarks):
    """استخراج landmarks من يد واحدة — 21 نقطة × 3 = 63 قيمة"""
    landmarks = []
    for landmark in hand_landmarks.landmark:
        landmarks.extend([landmark.x, landmark.y, landmark.z])
    return np.array(landmarks)


def normalize_landmarks(landmarks):
    """
    تطبيع landmarks نسبة للمعصم
    - بيطرح إحداثيات المعصم عشان تصير النقاط نسبية
    - بيقسم على أكبر مسافة عشان تصير القيم بين -1 و 1
    """
    landmarks = landmarks.reshape(-1, 3)
    wrist     = landmarks[0]
    landmarks = landmarks - wrist

    distances = np.linalg.norm(landmarks, axis=1)
    max_dist  = np.max(distances)

    if max_dist > 0:
        landmarks = landmarks / max_dist

    return landmarks.flatten()


def extract_two_hands_features(results):
    """
    استخراج features من يدين مع دعم يد واحدة
    - إيدين: left(63) + right(63) = 126
    - يد وحدة: hand(63) + zeros(63) = 126
    """
    if not results.multi_hand_landmarks:
        return None

    # ── حالة إيدين ──
    if len(results.multi_hand_landmarks) >= 2:
        left_hand  = None
        right_hand = None

        for idx, hand_lm in enumerate(results.multi_hand_landmarks):
            hand_label = results.multi_handedness[idx].classification[0].label
            if hand_label == "Left":
                left_hand = hand_lm
            else:
                right_hand = hand_lm

        # لو ما اتعرفت يد يمين ويد يسار بشكل صحيح — تجاهل الفريم
        if left_hand and right_hand:
            left_features  = normalize_landmarks(extract_landmarks(left_hand))
            right_features = normalize_landmarks(extract_landmarks(right_hand))
            return np.concatenate([left_features, right_features])
        else:
            return None

    # ── حالة يد وحدة ──
    elif len(results.multi_hand_landmarks) == 1:
        hand_lm      = results.multi_hand_landmarks[0]
        hand_features = normalize_landmarks(extract_landmarks(hand_lm))
        zeros         = np.zeros(63)
        hand_label    = results.multi_handedness[0].classification[0].label

        # اليد اليسار بتجي أول، اليمين بتجي تانية
        if hand_label == "Left":
            return np.concatenate([hand_features, zeros])
        else:
            return np.concatenate([zeros, hand_features])


# ─────────────────────────────────────────────
# حساب Motion Features
# ─────────────────────────────────────────────

def compute_velocity(landmarks_sequence):
    """
    حساب السرعة — الفرق بين كل فريم والفريم اللي قبله
    Input:  (30, 126)
    Output: (30, 126)
    """
    velocity    = np.zeros_like(landmarks_sequence)
    velocity[0] = np.zeros(landmarks_sequence.shape[1])  # الفريم الأول = 0

    for i in range(1, len(landmarks_sequence)):
        velocity[i] = landmarks_sequence[i] - landmarks_sequence[i - 1]

    return velocity


def compute_acceleration(velocity_sequence):
    """
    حساب التسارع — الفرق في السرعة بين الفريمات
    Input:  (30, 126)  ← velocity
    Output: (30, 126)
    """
    acceleration    = np.zeros_like(velocity_sequence)
    acceleration[0] = np.zeros(velocity_sequence.shape[1])  # الفريم الأول = 0

    for i in range(1, len(velocity_sequence)):
        acceleration[i] = velocity_sequence[i] - velocity_sequence[i - 1]

    return acceleration


# ─────────────────────────────────────────────
# معالجة فيديو واحد
# ─────────────────────────────────────────────

def process_video(video_path, include_motion=True):
    """
    معالجة فيديو واحد واستخراج features منه
    Returns:
        sequence: array بحجم (30, 378) لو include_motion=True
        sequence: array بحجم (30, 126) لو include_motion=False
        None: لو الفيديو ما فيه landmarks كافية
    """
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return None

    all_landmarks = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # تحويل للـ RGB عشان MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results   = hands.process(rgb_frame)
        features  = extract_two_hands_features(results)

        # بس نضيف الفريم لو اكتشفنا أيدي فيه
        if features is not None:
            all_landmarks.append(features)

    cap.release()

    # لو الفريمات الناجحة أقل من 30 — نتجاهل الفيديو
    if len(all_landmarks) < SEQUENCE_LENGTH:
        return None

    # Resampling لـ 30 فريم بالضبط لو عندنا أكثر
    if len(all_landmarks) > SEQUENCE_LENGTH:
        indices       = np.linspace(0, len(all_landmarks) - 1, SEQUENCE_LENGTH)
        indices       = np.floor(indices).astype(int)
        all_landmarks = [all_landmarks[i] for i in indices]

    landmarks_sequence = np.array(all_landmarks)  # (30, 126)

    if include_motion:
        # حساب velocity و acceleration
        velocity     = compute_velocity(landmarks_sequence)
        acceleration = compute_acceleration(velocity)  # ← نعطيه velocity مش landmarks

        # دمج: landmarks(126) + velocity(126) + acceleration(126) = 378
        sequence = np.concatenate([landmarks_sequence, velocity, acceleration], axis=1)
    else:
        sequence = landmarks_sequence

    return sequence


# ─────────────────────────────────────────────
# معالجة كل الفيديوهات
# ─────────────────────────────────────────────

def process_all_videos(include_motion=True):
    """
    معالجة كل الفيديوهات مع نظام Cache
    - الفيديوهات القديمة: بيجيبها من الـ cache مباشرة
    - الفيديوهات الجديدة: بيعالجها ويضيفها للـ cache
    """
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    sequences = []
    labels    = []

    print('\n' + '=' * 60)
    if include_motion:
        print('Processing Videos (Two Hands + Motion Features)')
    else:
        print('Processing Videos (Two Hands Only)')
    print('=' * 60 + '\n')

    # ── تحميل الـ Cache ──
    print('📦 تحميل الـ Cache...')
    cache = load_cache()
    print()

    # ── البحث عن الإشارات المتوفرة ──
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

    # إحصائيات الـ cache
    total_cached = 0
    total_new    = 0

    # ── معالجة كل إشارة ──
    for gesture_idx, gesture in enumerate(available_gestures):
        gesture_path = os.path.join(RAW_DIR, gesture)
        video_files  = [f for f in os.listdir(gesture_path) if f.endswith('.mp4')]

        print(f'Processing {gesture}: {len(video_files)} videos')

        success_count = 0
        cached_count  = 0
        new_count     = 0

        for video_file in tqdm(video_files, desc=gesture):
            video_path = os.path.join(gesture_path, video_file)

            # ── تحقق من الـ Cache ──
            if video_path in cache:
                # الفيديو معالج مسبقاً — جيب من الـ cache مباشرة
                sequence = cache[video_path]
                cached_count += 1
            else:
                # فيديو جديد — عالجه وضيفه للـ cache
                sequence = process_video(video_path, include_motion=include_motion)
                if sequence is not None:
                    cache[video_path] = sequence
                new_count += 1

            if sequence is not None:
                sequences.append(sequence)
                labels.append(gesture_idx)
                success_count += 1

        total_cached += cached_count
        total_new    += new_count

        print(f'  ✓ Processed: {success_count}/{len(video_files)}'
              f'  (cached: {cached_count}, new: {new_count})\n')

    # ── حفظ الـ Cache بعد ما خلصنا كل شي ──
    save_cache(cache)
    print(f'✓ Cache محدّث — إجمالي: {len(cache)} فيديو')
    print(f'  من الـ cache: {total_cached} | جديد: {total_new}\n')

    # ── تحويل لـ numpy arrays ──
    sequences = np.array(sequences)
    labels    = np.array(labels)

    print('=' * 60)
    print(f'Total sequences: {len(sequences)}')
    print(f'Sequence shape: {sequences.shape}')
    print(f'Features per frame: {sequences.shape[2]}')
    if include_motion:
        print(f'  - Landmarks:     126')
        print(f'  - Velocity:      126')
        print(f'  - Acceleration:  126')
        print(f'  - Total:         378')
    print(f'Labels shape: {labels.shape}')
    print('=' * 60 + '\n')

    # ── حفظ الـ Dataset ──
    data = {
        'sequences'      : sequences,
        'labels'         : labels,
        'gesture_names'  : available_gestures,
        'sequence_length': SEQUENCE_LENGTH,
        'two_hands'      : True,
        'include_motion' : include_motion,
        'feature_dim'    : sequences.shape[2]
    }

    if include_motion:
        output_file = os.path.join(PROCESSED_DIR, 'dataset_motion_features.pkl')
    else:
        output_file = os.path.join(PROCESSED_DIR, 'dataset_two_hands.pkl')

    with open(output_file, 'wb') as f:
        pickle.dump(data, f)

    print(f'✓ Dataset محفوظ: {output_file}')

    # ── توزيع البيانات ──
    print('\nGesture distribution:')
    for i, gesture in enumerate(available_gestures):
        count = np.sum(labels == i)
        print(f'  {gesture:15s}: {count:4d} samples')

    return sequences, labels


if __name__ == '__main__':
    sequences, labels = process_all_videos(include_motion=True)
    hands.close()