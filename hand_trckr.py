import cv2
import mediapipe as mp

def main():
    cap = cv2.VideoCapture(0)

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )

    joint_style = mp_draw.DrawingSpec(
        color=(0, 255, 0),
        thickness=2,
        circle_radius=4
    )

    bone_style = mp_draw.DrawingSpec(
        color=(255, 255, 255),
        thickness=2
    )

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    joint_style,
                    bone_style
                )

        cv2.imshow("Hand Tracker", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
