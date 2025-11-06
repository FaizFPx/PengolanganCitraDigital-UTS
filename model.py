import cv2
import mediapipe as mp
import numpy as np
import random
import time

# Inisialisasi MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

FINGERS_TIPS = [4, 8, 12, 16, 20]

class FingerMathModel:
    def __init__(self):
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.question = (random.randint(0, 5), random.randint(0, 5))
        self.show_correct_until = 0

    # Hitung jumlah jari terangkat per tangan
    def count_fingers(self, hand_landmarks, hand_label):
        landmarks = hand_landmarks.landmark
        finger_count = 0

        # Ibu jari
        if hand_label == "Right":
            if landmarks[FINGERS_TIPS[0]].x < landmarks[FINGERS_TIPS[0] - 1].x:
                finger_count += 1
        else:
            if landmarks[FINGERS_TIPS[0]].x > landmarks[FINGERS_TIPS[0] - 1].x:
                finger_count += 1

        # Jari lain
        for tip_id in FINGERS_TIPS[1:]:
            if landmarks[tip_id].y < landmarks[tip_id - 2].y:
                finger_count += 1
        return finger_count

    # Proses frame dari kamera dan kembalikan hasil visualisasi
    def process_frame(self, frame):
        frame = cv2.flip(frame, 1)

        # === Pra-pemrosesan ===
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        combined = np.hstack((gray, thresh))

        # === Deteksi jari ===
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)
        processed = frame.copy()
        total_fingers = 0

        if result.multi_hand_landmarks and result.multi_handedness:
            for idx, hand_landmarks in enumerate(result.multi_hand_landmarks):
                hand_label = result.multi_handedness[idx].classification[0].label
                mp_draw.draw_landmarks(processed, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                fingers = self.count_fingers(hand_landmarks, hand_label)
                total_fingers += fingers

                h, w, _ = processed.shape
                cx = int(hand_landmarks.landmark[0].x * w)
                cy = int(hand_landmarks.landmark[0].y * h)
                cv2.putText(processed, f"{hand_label}: {fingers} jari",
                            (cx - 100, cy - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # === Evaluasi matematika ===
        a, b = self.question
        correct_answer = a + b
        user_answer = total_fingers

        cv2.putText(processed, f"Soal: {a} + {b} = ?", (30, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3)
        cv2.putText(processed, f"Jawabanmu: {user_answer}", (30, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)

        current_time = time.time()
        if user_answer == correct_answer:
            cv2.putText(processed, "BENAR!", (30, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 4)
            if self.show_correct_until == 0:
                self.show_correct_until = current_time + 2

        elif current_time > self.show_correct_until:
            cv2.putText(processed, "Coba lagi...", (30, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        # Soal baru setelah delay
        if self.show_correct_until > 0 and current_time > self.show_correct_until:
            self.question = (random.randint(0, 5), random.randint(0, 5))
            self.show_correct_until = 0

        return processed, combined
