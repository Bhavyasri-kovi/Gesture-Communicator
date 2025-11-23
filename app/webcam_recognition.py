import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import os
import sys

# Import preprocess
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from preprocess import preprocess_image

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "asl_model.h5")

if not os.path.exists(MODEL_PATH):
    print("❌ Model file not found.")
    exit()

model = tf.keras.models.load_model(MODEL_PATH)
classes = [chr(i) for i in range(ord("A"), ord("Z") + 1)]

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1,
                       min_detection_confidence=0.6,
                       min_tracking_confidence=0.6)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

predicted_text = ""
last_pred = ""
stable_frames = 0
STABILITY_THRESHOLD = 7

print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    cropped = None

    if result.multi_hand_landmarks:
        for lm in result.multi_hand_landmarks:

            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

            xs = [p.x for p in lm.landmark]
            ys = [p.y for p in lm.landmark]

            xmin = int(min(xs) * w) - 20
            xmax = int(max(xs) * w) + 20
            ymin = int(min(ys) * h) - 20
            ymax = int(max(ys) * h) + 20

            xmin = max(0, xmin)
            ymin = max(0, ymin)
            xmax = min(w, xmax)
            ymax = min(h, ymax)

            cropped = frame[ymin:ymax, xmin:xmax]

    if cropped is None:
        cv2.putText(frame, "Prediction: No Hand", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    else:
        processed = preprocess_image(cropped)
        pred = model.predict(processed, verbose=0)[0]

        idx = np.argmax(pred)
        conf = pred[idx]
        char = classes[idx]

        if conf < 0.60:
            char = "NOTHING"

        if char == last_pred:
            stable_frames += 1
        else:
            stable_frames = 0

        last_pred = char

        if stable_frames > STABILITY_THRESHOLD:
            if char == "SPACE":
                predicted_text += " "
            elif char == "DELETE":
                predicted_text = predicted_text[:-1]
            elif char != "NOTHING":
                predicted_text += char

            stable_frames = 0

        cv2.putText(frame, f"Prediction: {char}", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)

    cv2.putText(frame, f"Text: {predicted_text}", (30, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("ASL Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
