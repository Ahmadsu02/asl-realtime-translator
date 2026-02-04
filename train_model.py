import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers
import os
import matplotlib.pyplot as plt

PROCESSED_DIR = 'processed_data'
MODEL_DIR = 'trained_model_two_hands'
EPOCHS = 100
BATCH_SIZE = 8
VALIDATION_SPLIT = 0.2


def load_data():
    data_path = os.path.join(PROCESSED_DIR, 'dataset_two_hands.pkl')
    if not os.path.exists(data_path):
        data_path = os.path.join(PROCESSED_DIR, 'dataset.pkl')

    with open(data_path, 'rb') as f:
        data = pickle.load(f)

    sequences = data['sequences']
    labels = data['labels']
    gesture_names = data['gesture_names']

    print('=' * 60)
    print('Dataset Info')
    print('=' * 60)
    print(f'Sequences shape: {sequences.shape}')
    print(f'Labels shape: {labels.shape}')
    print(f'Number of classes: {len(gesture_names)}')
    print(f'Gesture names: {gesture_names}')
    print('=' * 60 + '\n')

    return sequences, labels, gesture_names


def create_model(input_shape, num_classes):
    model = keras.Sequential([
        layers.Input(shape=input_shape),

        layers.LSTM(128, return_sequences=True),
        layers.Dropout(0.3),

        layers.LSTM(64),
        layers.Dropout(0.3),

        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),

        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def plot_history(history, save_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history.history['accuracy'], label='Train')
    ax1.plot(history.history['val_accuracy'], label='Validation')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(history.history['loss'], label='Train')
    ax2.plot(history.history['val_loss'], label='Validation')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    print(f'\n✓ Training plot saved: {save_path}')


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    sequences, labels, gesture_names = load_data()

    num_classes = len(gesture_names)
    input_shape = (sequences.shape[1], sequences.shape[2])

    X_train, X_test, y_train, y_test = train_test_split(
        sequences, labels, test_size=0.2, random_state=42, stratify=labels
    )

    print(f'Training set: {X_train.shape[0]} samples')
    print(f'Test set: {X_test.shape[0]} samples\n')

    model = create_model(input_shape, num_classes)

    print('=' * 60)
    print('Model Architecture')
    print('=' * 60)
    model.summary()
    print('=' * 60 + '\n')

    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True
    )

    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-6
    )

    print('Training started...\n')

    history = model.fit(
        X_train, y_train,
        validation_split=VALIDATION_SPLIT,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )

    print('\n' + '=' * 60)
    print('Evaluating on test set...')
    print('=' * 60)

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)

    print(f'\nTest Loss: {test_loss:.4f}')
    print(f'Test Accuracy: {test_acc:.4f}')
    print('=' * 60 + '\n')

    model_path = os.path.join(MODEL_DIR, 'lstm_model.keras')
    model.save(model_path)
    print(f'✓ Model saved: {model_path}')

    metadata = {
        'gesture_names': gesture_names,
        'input_shape': input_shape,
        'num_classes': num_classes,
        'test_accuracy': float(test_acc),
        'test_loss': float(test_loss)
    }

    metadata_path = os.path.join(MODEL_DIR, 'metadata.pkl')
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    print(f'✓ Metadata saved: {metadata_path}')

    plot_path = os.path.join(MODEL_DIR, 'training_history.png')
    plot_history(history, plot_path)

    print('\n' + '=' * 60)
    print('Training Complete!')
    print('=' * 60)


if __name__ == '__main__':
    main()