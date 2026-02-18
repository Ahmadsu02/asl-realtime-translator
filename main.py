"""
Test Hand Detection & Landmarks
فحص إذا MediaPipe بيشوف اليدين صح
"""
import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


def main():
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,  # يدين
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    )

    print("\n" + "=" * 60)
    print("Hand Detection Test")
    print("=" * 60)
    print("Instructions:")
    print("  - Do 'help' gesture (both hands)")
    print("  - Watch the console for detection info")
    print("  - Press 'q' to quit")
    print("=" * 60 + "\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb_frame)

        # Info overlay
        info_y = 30

        if results.multi_hand_landmarks:
            num_hands = len(results.multi_hand_landmarks)

            # Draw landmarks
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style()
                )

            # Display info
            cv2.putText(frame, f"Hands Detected: {num_hands}", (10, info_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            info_y += 30

            # Which hands
            for idx, hand_lm in enumerate(results.multi_hand_landmarks):
                hand_label = results.multi_handedness[idx].classification[0].label
                confidence = results.multi_handedness[idx].classification[0].score

                cv2.putText(frame, f"Hand {idx + 1}: {hand_label} ({confidence:.2f})",
                            (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                info_y += 25

                # Count landmarks
                num_landmarks = len(hand_lm.landmark)
                cv2.putText(frame, f"  Landmarks: {num_landmarks}",
                            (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)
                info_y += 25

            # Check if both hands detected
            if num_hands == 2:
                cv2.putText(frame, "BOTH HANDS DETECTED!", (10, info_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                info_y += 35

                # Get hand labels
                left_detected = False
                right_detected = False

                for idx in range(len(results.multi_handedness)):
                    label = results.multi_handedness[idx].classification[0].label
                    if label == "Left":
                        left_detected = True
                    elif label == "Right":
                        right_detected = True

                if left_detected and right_detected:
                    cv2.putText(frame, "LEFT + RIGHT OK!", (10, info_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, "WARNING: Same hand detected twice!", (10, info_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                print(f"✓ Both hands: Left={left_detected}, Right={right_detected}")

            elif num_hands == 1:
                hand_label = results.multi_handedness[0].classification[0].label
                cv2.putText(frame, f"Only {hand_label} hand detected", (10, info_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                print(f"⚠ Only one hand: {hand_label}")

        else:
            cv2.putText(frame, "No hands detected", (10, info_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Instructions
        cv2.putText(frame, "Press 'q' to quit", (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow('Hand Detection Test', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

    print("\nTest completed!")


if __name__ == '__main__':
    main()