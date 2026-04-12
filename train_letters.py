"""
تدريب موديل الأحرف والأرقام (A-Z, 0-9)
- يستخرج landmarks من الصور بـ MediaPipe
- يبني موديل خفيف للإشارات الستاتيكية
- يحفظ الموديل في trained_models_letters/
"""

import cv2
import mediapipe as mp
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from tqdm import tqdm

# ─────────────────────────────────────────────
# الإعدادات
# ─────────────────────────────────────────────
DATASET_DIR  = 'asl_dataset'
OUTPUT_DIR   = 'trained_models_letters'
CACHE_FILE   = os.path.join(OUTPUT_DIR, 'landmarks_cache.pkl')
EPOCHS       = 100
BATCH_SIZE   = 32
TEST_SIZE    = 0.2

# ─────────────────────────────────────────────
# إعداد MediaPipe
# ─────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands    = mp_hands.Hands(
    static_image_mode=True,      # صور ثابتة مش فيديو
    max_num_hands=1,             # يد وحدة للأحرف
    min_detection_confidence=0.3 # تخفيض عشان يكتشف أكثر
)


# ─────────────────────────────────────────────
# استخراج Landmarks من صورة
# ─────────────────────────────────────────────

def extract_landmarks_from_image(image_path):
    """
    استخراج landmarks من صورة واحدة
    Returns: array(63,) أو None لو ما اكتشف يد
    """
    img = cv2.imread(image_path)
    if img is None:
        return None

    # تحويل للـ RGB
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if not results.multi_hand_landmarks:
        return None

    # أخذ أول يد
    hand_lm = results.multi_hand_landmarks[0]

    # استخراج النقاط
    landmarks = []
    for lm in hand_lm.landmark:
        landmarks.extend([lm.x, lm.y, lm.z])

    landmarks = np.array(landmarks)  # (63,)

    # التطبيع نسبة للمعصم
    landmarks = landmarks.reshape(-1, 3)
    wrist     = landmarks[0]
    landmarks = landmarks - wrist
    max_dist  = np.max(np.linalg.norm(landmarks, axis=1))
    if max_dist > 0:
        landmarks = landmarks / max_dist

    return landmarks.flatten()

# ─────────────────────────────────────────────
# Data Augmentation للصور
# ─────────────────────────────────────────────

def augment_landmarks(landmarks, n=8):
    """
    توليد نسخ معدلة من الـ landmarks
    عشان نعوض قلة البيانات (70 صورة → 700+)
    """
    augmented = [landmarks ]
    lm = landmarks.reshape(-1, 3)

    for _ in range(n - 1):
        aug = lm.copy()

        # إضافة noise بسيط
        aug += np.random.normal(0, 0.01, aug.shape)

        # تغيير scale بسيط
        scale = np.random.uniform(0.9, 1.1)
        aug   = aug * scale

        # تدوير بسيط حول المحور Z
        angle   = np.random.uniform(-15, 15) * np.pi / 180
        cos_a   = np.cos(angle)
        sin_a   = np.sin(angle)
        rot     = np.array([[cos_a, -sin_a, 0],
                             [sin_a,  cos_a, 0],
                             [0,      0,     1]])
        aug = (aug @ rot.T)

        # إعادة التطبيع
        max_dist = np.max(np.linalg.norm(aug, axis=1))
        if max_dist > 0:
            aug = aug / max_dist

        augmented.append(aug.flatten())

    return augmented


# ─────────────────────────────────────────────
# تحميل الداتاسيت
# ─────────────────────────────────────────────

def load_dataset():
    """
    تحميل كل الصور واستخراج الـ landmarks منها
    مع نظام Cache لتجنب إعادة المعالجة
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # تحميل الـ Cache لو موجود
    if os.path.exists(CACHE_FILE):
        print('✓ تحميل من الـ Cache...')
        with open(CACHE_FILE, 'rb') as f:
            return pickle.load(f)

    print('\n' + '=' * 60)
    print('📂 استخراج Landmarks من الصور...')
    print('=' * 60 + '\n')

    X = []  # landmarks
    y = []  # labels

    # قراءة كل الكلاسات
    classes = sorted(os.listdir(DATASET_DIR))
    print(f'Classes found: {classes}\n')

    success_total = 0
    fail_total    = 0

    for class_name in tqdm(classes, desc='Processing classes'):
        class_path = os.path.join(DATASET_DIR, class_name)

        if not os.path.isdir(class_path):
            continue

        image_files = [f for f in os.listdir(class_path)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        success_count = 0

        for img_file in image_files:
            img_path  = os.path.join(class_path, img_file)
            landmarks = extract_landmarks_from_image(img_path)

            if landmarks is not None:
                # إضافة الأصل + augmented versions
                augmented = augment_landmarks(landmarks, n=9)
                for aug_lm in augmented:
                    X.append(aug_lm)
                    y.append(class_name)
                success_count += 1
            else:
                fail_total += 1

        success_total += success_count

    X = np.array(X)
    y = np.array(y)

    print(f'\n✓ نجح: {success_total} صورة')
    print(f'⚠️  فشل: {fail_total} صورة (ما اكتشف يد)')
    print(f'✓ إجمالي العينات بعد Augmentation: {len(X)}')
    print(f'✓ Classes: {len(np.unique(y))}')

    # حفظ الـ Cache
    data = {'X': X, 'y': y, 'classes': np.unique(y).tolist()}
    with open(CACHE_FILE, 'wb') as f:
        pickle.dump(data, f)
    print(f'✓ Cache محفوظ: {CACHE_FILE}')

    return data


# ─────────────────────────────────────────────
# بناء الموديل
# ─────────────────────────────────────────────

def create_letters_model(input_dim, num_classes):
    """
    موديل خفيف للإشارات الستاتيكية
    Input: (63,) — landmarks يد وحدة
    Output: احتمالية كل حرف/رقم
    """
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),

        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),

        layers.Dense(num_classes, activation='softmax')
    ], name='ASL_Letters')

    return model


# ─────────────────────────────────────────────
# التدريب
# ─────────────────────────────────────────────

def train():
    print('\n' + '=' * 60)
    print('🚀 تدريب موديل الأحرف والأرقام')
    print('=' * 60)

    # تحميل البيانات
    data    = load_dataset()
    X       = data['X']
    y_raw   = data['y']
    classes = data['classes']

    # تحويل Labels لأرقام
    le      = LabelEncoder()
    y       = le.fit_transform(y_raw)
    classes = le.classes_.tolist()

    print(f'\n📊 البيانات:')
    print(f'  X shape: {X.shape}')
    print(f'  Classes: {len(classes)} → {classes}')

    # تقسيم Train/Test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=42, stratify=y
    )

    print(f'\n  Train: {len(X_train)} samples')
    print(f'  Test:  {len(X_test)} samples')

    # بناء الموديل
    model = create_letters_model(X.shape[1], len(classes))
    model.summary()

    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Callbacks
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    )

    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=7,
        min_lr=1e-6,
        verbose=1
    )

    checkpoint = keras.callbacks.ModelCheckpoint(
        os.path.join(OUTPUT_DIR, 'best_model.keras'),
        monitor='val_accuracy',
        save_best_only=True,
        verbose=0
    )

    # التدريب
    print('\n🔥 بدء التدريب...')
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stopping, reduce_lr, checkpoint],
        verbose=1
    )

    # تقييم
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f'\n{"=" * 60}')
    print(f'✅ Test Accuracy: {test_acc * 100:.2f}%')
    print(f'{"=" * 60}')

    # حفظ الموديل النهائي
    model_path = os.path.join(OUTPUT_DIR, 'letters_model.keras')
    model.save(model_path)

    # حفظ الـ Metadata
    metadata = {
        'classes'    : classes,
        'num_classes': len(classes),
        'input_dim'  : X.shape[1],
        'test_accuracy': float(test_acc),
        'label_encoder': le,
        'model_path' : model_path,
    }

    meta_path = os.path.join(OUTPUT_DIR, 'letters_metadata.pkl')
    with open(meta_path, 'wb') as f:
        pickle.dump(metadata, f)

    print(f'\n✓ الموديل محفوظ: {model_path}')
    print(f'✓ Metadata محفوظ: {meta_path}')

    # رسم نتائج التدريب
    _plot_history(history)

    return model, metadata


def _plot_history(history):
    """رسم منحنيات التدريب"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history['accuracy'],     label='Train', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Val',   linewidth=2)
    axes[0].set_title('Accuracy', fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history.history['loss'],     label='Train', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Val',   linewidth=2)
    axes[1].set_title('Loss', fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, 'training_history.png')
    plt.savefig(plot_path, dpi=300)
    print(f'✓ Training plot: {plot_path}')
    plt.close()


if __name__ == '__main__':
    model, metadata = train()
    hands.close()
    print('\n✅ اكتمل التدريب!')