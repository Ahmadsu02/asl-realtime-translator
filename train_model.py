"""
تدريب Ensemble Models
- LSTM
- GRU
- CNN-LSTM
"""
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers
import os
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import time

PROCESSED_DIR = 'processed_data'
ENSEMBLE_DIR = 'trained_models_ensemble'
EPOCHS = 150
BATCH_SIZE = 16
VALIDATION_SPLIT = 0.2


# ============================================
# DATA AUGMENTATION (نفس اللي عندك)
# ============================================

def time_warp(sequence, speed_range=(0.8, 1.2)):
    speed = np.random.uniform(*speed_range)
    old_length = len(sequence)
    new_length = int(old_length / speed)

    if new_length < 10:
        new_length = 10

    indices = np.linspace(0, old_length - 1, new_length).astype(int)
    indices = np.clip(indices, 0, old_length - 1)
    warped = sequence[indices]

    if len(warped) != old_length:
        final_indices = np.linspace(0, len(warped) - 1, old_length).astype(int)
        final_indices = np.clip(final_indices, 0, len(warped) - 1)
        warped = warped[final_indices]

    #  إعادة حساب velocity وacceleration بعد الـ warp
    if warped.shape[1] == 378:
        landmarks = warped[:, :126]

        # إعادة حساب velocity
        velocity = np.zeros_like(landmarks)
        velocity[1:] = landmarks[1:] - landmarks[:-1]

        # إعادة حساب acceleration
        acceleration = np.zeros_like(velocity)
        acceleration[1:] = velocity[1:] - velocity[:-1]

        warped = np.concatenate([landmarks, velocity, acceleration], axis=1)

    return warped

def add_noise(sequence, noise_level=0.01):
    noise = np.random.normal(0, noise_level, sequence.shape)
    return sequence + noise


def scale_transform(sequence, scale_range=(0.9, 1.1)):
    scale = np.random.uniform(*scale_range)
    return sequence * scale


def rotation_augment(sequence, max_angle=15):
    angle = np.random.uniform(-max_angle, max_angle) * np.pi / 180

    if sequence.shape[1] == 378:
        landmarks    = sequence[:, :126]
        velocity     = sequence[:, 126:252]
        acceleration = sequence[:, 252:]

        # تدوير الثلاثة بنفس الزاوية
        rotated_landmarks    = rotate_landmarks(landmarks, angle)
        rotated_velocity     = rotate_landmarks(velocity, angle)
        rotated_acceleration = rotate_landmarks(acceleration, angle)

        return np.concatenate([
            rotated_landmarks,
            rotated_velocity,
            rotated_acceleration
        ], axis=1)
    else:
        return rotate_landmarks(sequence, angle)

def rotate_landmarks(landmarks, angle):
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)

    rotation_matrix = np.array([
        [cos_a, -sin_a, 0],
        [sin_a, cos_a, 0],
        [0, 0, 1]
    ])

    frames, total_features = landmarks.shape
    num_points = total_features // 3
    reshaped = landmarks.reshape(frames, num_points, 3)
    rotated = np.zeros_like(reshaped)

    for i in range(frames):
        for j in range(num_points):
            rotated[i, j] = reshaped[i, j] @ rotation_matrix.T

    return rotated.reshape(frames, total_features)


def augment_sequence(sequence, augmentation_strength=0.5):
    aug_sequence = sequence.copy()

    if np.random.random() < augmentation_strength:
        aug_sequence = time_warp(aug_sequence)

    if np.random.random() < augmentation_strength * 0.6:
        aug_sequence = add_noise(aug_sequence, noise_level=0.005)

    if np.random.random() < augmentation_strength * 0.8:
        aug_sequence = scale_transform(aug_sequence)

    if np.random.random() < augmentation_strength * 0.6:
        aug_sequence = rotation_augment(aug_sequence, max_angle=10)

    return aug_sequence


class DataGenerator(keras.utils.Sequence):
    def __init__(self, X, y, batch_size=16, augment=True, shuffle=True):
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.augment = augment
        self.shuffle = shuffle
        self.indices = np.arange(len(self.X))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.X) / self.batch_size))

    def __getitem__(self, index):
        batch_indices = self.indices[index * self.batch_size:(index + 1) * self.batch_size]
        X_batch = []
        y_batch = []

        for idx in batch_indices:
            sequence = self.X[idx].copy()
            if self.augment:
                sequence = augment_sequence(sequence)
            X_batch.append(sequence)
            y_batch.append(self.y[idx])

        return np.array(X_batch), np.array(y_batch)

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)


# ============================================
# MODEL ARCHITECTURES
# ============================================

def create_lstm_model(input_shape, num_classes):
    """
    Model 1: Bidirectional LSTM (نفس اللي عندك)
    """
    model = keras.Sequential([
        layers.Input(shape=input_shape),

        layers.Bidirectional(
            layers.LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)
        ),
        layers.BatchNormalization(),

        layers.Bidirectional(
            layers.LSTM(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)
        ),
        layers.BatchNormalization(),

        layers.LSTM(32, dropout=0.2),
        layers.BatchNormalization(),

        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),

        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),

        layers.Dense(num_classes, activation='softmax')
    ], name='BiLSTM')

    return model


def create_gru_model(input_shape, num_classes):
    """
    Model 2: Bidirectional GRU (أسرع من LSTM)
    """
    model = keras.Sequential([
        layers.Input(shape=input_shape),

        layers.Bidirectional(
            layers.GRU(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)
        ),
        layers.BatchNormalization(),

        layers.Bidirectional(
            layers.GRU(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)
        ),
        layers.BatchNormalization(),

        layers.GRU(32, dropout=0.2),
        layers.BatchNormalization(),

        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),

        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),

        layers.Dense(num_classes, activation='softmax')
    ], name='BiGRU')

    return model


def create_cnn_lstm_model(input_shape, num_classes):
    """
    Model 3: CNN-LSTM Hybrid
    CNN يستخرج spatial features
    LSTM يستخرج temporal features

    الإصلاح: حذف MaxPooling الأول للحفاظ على temporal info
    30 frames → Conv → 30 → MaxPooling → 15 → LSTM
    """
    model = keras.Sequential([
        layers.Input(shape=input_shape),

        # CNN Layer 1 — بدون MaxPooling عشان نحافظ على الـ frames
        layers.Conv1D(64, kernel_size=3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),

        # CNN Layer 2 — MaxPooling مرة وحدة بس: 30 → 15
        layers.Conv1D(128, kernel_size=3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.2),

        # LSTM يشتغل على 15 frame — كافي للـ temporal context
        layers.Bidirectional(
            layers.LSTM(64, return_sequences=True, dropout=0.2)
        ),
        layers.BatchNormalization(),

        layers.LSTM(32, dropout=0.2),
        layers.BatchNormalization(),

        # Dense layers
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),

        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),

        layers.Dense(num_classes, activation='softmax')
    ], name='CNN_LSTM')

    return model

# ============================================
# TRAINING FUNCTIONS
# ============================================

def create_learning_rate_schedule(initial_lr=0.001, warmup_epochs=10, total_epochs=150):
    def lr_schedule(epoch):
        if epoch < warmup_epochs:
            return initial_lr * (epoch + 1) / warmup_epochs
        else:
            progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
            cosine_decay = 0.5 * (1 + np.cos(np.pi * progress))
            return initial_lr * cosine_decay

    return lr_schedule


def train_single_model(model_name, model, X_train_split, y_train_split,
                       X_val_split, y_val_split, save_dir):
    """
    تدريب نموذج واحد
    """
    print(f'\n{"=" * 70}')
    print(f'🔥 Training {model_name}')
    print(f'{"=" * 70}')

    # Compile
    initial_lr = 0.001
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=initial_lr),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Callbacks
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=20,
        restore_best_weights=True,
        verbose=1
    )

    lr_schedule = create_learning_rate_schedule(
        initial_lr=initial_lr,
        warmup_epochs=10,
        total_epochs=EPOCHS
    )
    lr_callback = keras.callbacks.LearningRateScheduler(lr_schedule, verbose=0)

    checkpoint = keras.callbacks.ModelCheckpoint(
        os.path.join(save_dir, 'best_model.keras'),
        monitor='val_accuracy',
        save_best_only=True,
        verbose=0
    )

    callbacks = [early_stopping, lr_callback, checkpoint]

    # Training with augmentation
    train_gen = DataGenerator(X_train_split, y_train_split,
                              batch_size=BATCH_SIZE, augment=True)
    val_gen = DataGenerator(X_val_split, y_val_split,
                            batch_size=BATCH_SIZE, augment=False, shuffle=False)

    start_time = time.time()

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    training_time = time.time() - start_time

    print(f'\n✅ {model_name} training complete!')
    print(f'   Time: {training_time / 60:.1f} minutes')
    print(f'   Best val accuracy: {max(history.history["val_accuracy"]):.4f}')

    return model, history, training_time


def load_data():
    """تحميل البيانات"""
    data_path = os.path.join(PROCESSED_DIR, 'dataset_motion_features.pkl')

    if not os.path.exists(data_path):
        data_path = os.path.join(PROCESSED_DIR, 'dataset_two_hands.pkl')

    if not os.path.exists(data_path):
        raise FileNotFoundError('No dataset found!')

    with open(data_path, 'rb') as f:
        data = pickle.load(f)

    return data['sequences'], data['labels'], data['gesture_names']


def evaluate_ensemble(models, X_test, y_test, gesture_names):
    """
    تقييم Ensemble باستخدام Soft Voting
    """
    print(f'\n{"=" * 70}')
    print('🎯 ENSEMBLE EVALUATION (Soft Voting)')
    print(f'{"=" * 70}')

    # كل نموذج يتنبأ
    predictions = []
    for name, model in models.items():
        pred = model.predict(X_test, verbose=0)
        predictions.append(pred)

        # دقة كل نموذج
        pred_classes = np.argmax(pred, axis=1)
        acc = np.mean(pred_classes == y_test)
        print(f'  {name:15s}: {acc * 100:.2f}%')

    # متوسط الـ predictions
    ensemble_pred = np.mean(predictions, axis=0)
    ensemble_classes = np.argmax(ensemble_pred, axis=1)

    # دقة الـ ensemble
    ensemble_acc = np.mean(ensemble_classes == y_test)

    print(f'\n  {"ENSEMBLE":15s}: {ensemble_acc * 100:.2f}% ⭐')
    print(f'{"=" * 70}')

    # Classification report
    print('\n📊 Ensemble Classification Report:')
    print(classification_report(y_test, ensemble_classes, target_names=gesture_names))

    return ensemble_acc, ensemble_pred


def plot_comparison(histories, ensemble_acc, save_dir):
    """
    رسم مقارنة بين النماذج
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Training Accuracy
    for name, history in histories.items():
        axes[0, 0].plot(history.history['accuracy'], label=name, linewidth=2)
    axes[0, 0].set_title('Training Accuracy', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # Validation Accuracy
    for name, history in histories.items():
        axes[0, 1].plot(history.history['val_accuracy'], label=name, linewidth=2)
    axes[0, 1].axhline(ensemble_acc, color='red', linestyle='--',
                       label=f'Ensemble ({ensemble_acc * 100:.1f}%)', linewidth=2)
    axes[0, 1].set_title('Validation Accuracy', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # Training Loss
    for name, history in histories.items():
        axes[1, 0].plot(history.history['loss'], label=name, linewidth=2)
    axes[1, 0].set_title('Training Loss', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    # Validation Loss
    for name, history in histories.items():
        axes[1, 1].plot(history.history['val_loss'], label=name, linewidth=2)
    axes[1, 1].set_title('Validation Loss', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'ensemble_comparison.png'), dpi=300)
    print(f'\n✓ Comparison plot saved: {save_dir}/ensemble_comparison.png')
    plt.close()


def main():
    print('\n' + '=' * 70)
    print('🚀 ENSEMBLE TRAINING - 3 MODELS')
    print('=' * 70)

    # إنشاء المجلدات
    os.makedirs(ENSEMBLE_DIR, exist_ok=True)

    model_dirs = {
        'BiLSTM': os.path.join(ENSEMBLE_DIR, 'model_lstm'),
        'BiGRU': os.path.join(ENSEMBLE_DIR, 'model_gru'),
        'CNN-LSTM': os.path.join(ENSEMBLE_DIR, 'model_cnn_lstm')
    }

    for dir_path in model_dirs.values():
        os.makedirs(dir_path, exist_ok=True)

    # تحميل البيانات
    print('\n📊 Loading data...')
    sequences, labels, gesture_names = load_data()

    num_classes = len(gesture_names)
    input_shape = (sequences.shape[1], sequences.shape[2])

    print(f'  Sequences: {sequences.shape}')
    print(f'  Classes: {num_classes}')
    print(f'  Gestures: {gesture_names}')

    # Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        sequences, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # Train/Validation split
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    print(f'\n  Train: {len(X_train_split)} samples')
    print(f'  Validation: {len(X_val_split)} samples')
    print(f'  Test: {len(X_test)} samples')

    # إنشاء النماذج
    models_to_train = {
        'BiLSTM': create_lstm_model(input_shape, num_classes),
        'BiGRU': create_gru_model(input_shape, num_classes),
        'CNN-LSTM': create_cnn_lstm_model(input_shape, num_classes)
    }

    # تدريب كل نموذج
    trained_models = {}
    histories = {}
    training_times = {}

    total_start = time.time()

    for model_name, model in models_to_train.items():
        model, history, train_time = train_single_model(
            model_name, model,
            X_train_split, y_train_split,
            X_val_split, y_val_split,
            model_dirs[model_name]
        )

        # حفظ النموذج
        model_path = os.path.join(model_dirs[model_name], 'model.keras')
        model.save(model_path)

        trained_models[model_name] = model
        histories[model_name] = history
        training_times[model_name] = train_time

    total_time = time.time() - total_start

    print(f'\n{"=" * 70}')
    print('⏱️  TRAINING TIME SUMMARY')
    print(f'{"=" * 70}')
    for name, t in training_times.items():
        print(f'  {name:15s}: {t / 60:.1f} minutes')
    print(f'  {"TOTAL":15s}: {total_time / 60:.1f} minutes')
    print(f'{"=" * 70}')

    # تقييم على Test set
    print(f'\n{"=" * 70}')
    print('📈 INDIVIDUAL MODEL PERFORMANCE ON TEST SET')
    print(f'{"=" * 70}')

    test_accuracies = {}
    for name, model in trained_models.items():
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
        test_accuracies[name] = test_acc
        print(f'  {name:15s}: {test_acc * 100:.2f}%')

    # تقييم Ensemble
    ensemble_acc, ensemble_pred = evaluate_ensemble(
        trained_models, X_test, y_test, gesture_names
    )

    # رسم المقارنة
    plot_comparison(histories, ensemble_acc, ENSEMBLE_DIR)

    # حفظ Metadata
    metadata = {
        'gesture_names': gesture_names,
        'num_classes': num_classes,
        'input_shape': input_shape,
        'test_accuracies': {name: float(acc) for name, acc in test_accuracies.items()},
        'ensemble_accuracy': float(ensemble_acc),
        'training_times': {name: float(t) for name, t in training_times.items()},
        'total_training_time': float(total_time),
        'model_paths': {name: os.path.join(ENSEMBLE_DIR, f'model_{name.lower().replace("-", "_")}')
                        for name in trained_models.keys()}
    }

    metadata_path = os.path.join(ENSEMBLE_DIR, 'ensemble_metadata.pkl')
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)

    print(f'\n✓ Ensemble metadata saved: {metadata_path}')

    # النتيجة النهائية
    print(f'\n{"=" * 70}')
    print('🎉 FINAL RESULTS')
    print(f'{"=" * 70}')
    print(f'  BiLSTM:      {test_accuracies["BiLSTM"] * 100:.2f}%')
    print(f'  BiGRU:       {test_accuracies["BiGRU"] * 100:.2f}%')
    print(f'  CNN-LSTM:    {test_accuracies["CNN-LSTM"] * 100:.2f}%')
    print(f'  ─────────────────────────')
    print(f'  ENSEMBLE:    {ensemble_acc * 100:.2f}% ⭐')
    improvement = ensemble_acc - max(test_accuracies.values())
    print(f'  Improvement: +{improvement * 100:.2f}%')
    print(f'{"=" * 70}')

    print(f'\n✅ All models saved in: {ENSEMBLE_DIR}/')
    print('   You can now use test_ensemble_realtime.py for testing!')


if __name__ == '__main__':
    main()