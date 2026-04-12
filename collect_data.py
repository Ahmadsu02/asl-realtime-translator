import cv2
import os
import time
from datetime import datetime

GESTURES = ['hello', 'thanks', 'yes', 'no', 'help', 'please', 'sorry',
            'stop', 'loveyou', 'good', 'I', 'father', 'mother',
            'want', 'what', 'cat','more', 'goto','sign','done']
OUTPUT_DIR = 'raw_videos'
COUNTDOWN = 3
RECORDING_DURATION = 3
FPS = 30


def create_directories():
    for gesture in GESTURES:
        path = os.path.join(OUTPUT_DIR, gesture)
        os.makedirs(path, exist_ok=True)


def get_next_filename(gesture):
    path = os.path.join(OUTPUT_DIR, gesture)
    existing = [f for f in os.listdir(path) if f.endswith('.mp4')]
    num = len(existing) + 1
    return os.path.join(path, f'{gesture}_{num:03d}.mp4')


def record_gesture(gesture, cap, width, height):
    print(f'\n{"=" * 60}')
    print(f'Recording: {gesture.upper()}')
    print(f'{"=" * 60}')

    filename = get_next_filename(gesture)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, FPS, (width, height))

    for i in range(COUNTDOWN, 0, -1):
        ret, frame = cap.read()
        if not ret:
            return False

        frame = cv2.flip(frame, 1)

        text = f'Get ready: {i}'
        cv2.putText(frame, text, (50, 100), cv2.FONT_HERSHEY_SIMPLEX,
                    2, (0, 255, 255), 3)
        cv2.putText(frame, f'Gesture: {gesture}', (50, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)

        cv2.imshow('Data Collection', frame)
        cv2.waitKey(1000)

    start_time = time.time()
    frame_count = 0

    while time.time() - start_time < RECORDING_DURATION:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        elapsed = time.time() - start_time
        remaining = RECORDING_DURATION - elapsed

        cv2.circle(frame, (30, 30), 20, (0, 0, 255), -1)
        cv2.putText(frame, 'RECORDING', (60, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, f'{remaining:.1f}s', (50, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
        cv2.putText(frame, f'Gesture: {gesture}', (50, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)

        out.write(frame)
        cv2.imshow('Data Collection', frame)
        cv2.waitKey(1)
        frame_count += 1

    out.release()
    print(f'✓ Saved: {filename} ({frame_count} frames)')
    return True


def main():
    print('\n' + '=' * 60)
    print('ASL Data Collection Tool')
    print('=' * 60)
    print('\nGestures to record:')
    for i, g in enumerate(GESTURES, 1):
        print(f'{i}. {g}')
    print('\nControls:')
    print('  SPACE: Record current gesture')
    print('  n: Next gesture')
    print('  p: Previous gesture')
    print('  q: Quit')
    print('=' * 60)

    create_directories()

    cap = cv2.VideoCapture(1)

    if not cap.isOpened():
        print('Trying camera 0...')
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print('Error: Cannot open camera')
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_FPS, FPS)

    print(f'\nCamera: {width}x{height} @ {FPS}fps')

    current_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        gesture = GESTURES[current_idx]
        path = os.path.join(OUTPUT_DIR, gesture)
        recorded = len([f for f in os.listdir(path) if f.endswith('.mp4')])

        cv2.putText(frame, f'Gesture: {gesture} ({current_idx + 1}/{len(GESTURES)})',
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f'Recorded: {recorded} videos',
                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, 'SPACE: Record | n: Next | p: Prev | q: Quit',
                    (20, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

        cv2.imshow('Data Collection', frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):
            if record_gesture(gesture, cap, width, height):
                time.sleep(0.5)
        elif key == ord('n'):
            current_idx = (current_idx + 1) % len(GESTURES)
        elif key == ord('p'):
            current_idx = (current_idx - 1) % len(GESTURES)
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print('\n' + '=' * 60)
    print('Collection Summary:')
    print('=' * 60)
    for gesture in GESTURES:
        path = os.path.join(OUTPUT_DIR, gesture)
        count = len([f for f in os.listdir(path) if f.endswith('.mp4')])
        print(f'{gesture:15s}: {count:3d} videos')
    print('=' * 60)


if __name__ == '__main__':
    main()