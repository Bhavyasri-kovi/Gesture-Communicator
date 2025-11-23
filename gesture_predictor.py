import numpy as np
import joblib
import mediapipe as mp
import cv2
import os

# =========================================================
#  FIXED PATH HANDLING FOR gesture_model.pkl
# =========================================================

# Current file directory (…/Gesture-Communicator)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Try loading model from: app/gesture_model.pkl
path_in_app = os.path.join(BASE_DIR, "gesture_model.pkl")

# Try loading model from: Gesture-Communicator/gesture_model.pkl
path_in_parent = os.path.join(BASE_DIR, "..", "gesture_model.pkl")

# Resolve correct path
if os.path.exists(path_in_app):
    MODEL_PATH = path_in_app
elif os.path.exists(path_in_parent):
    MODEL_PATH = os.path.abspath(path_in_parent)
else:
    raise FileNotFoundError(
        f"❌ gesture_model.pkl not found.\n"
        f"Tried:\n{path_in_app}\n{path_in_parent}\n"
        f"Please confirm the file location."
    )

print(f"✅ Loaded gesture model from: {MODEL_PATH}")

gesture_model = joblib.load(MODEL_PATH)

# =========================================================
#  MEDIAPIPE HAND TRACKING
# =========================================================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# =========================================================
#  EXTRACT LANDMARKS
# =========================================================
def extract_landmarks(frame):
    """
    Convert webcam frame → 63 landmark features (x,y,z of 21 points)
    """
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if not result.multi_hand_landmarks:
        return None

    landmarks = result.multi_hand_landmarks[0].landmark

    data = []
    for lm in landmarks:
        data += [lm.x, lm.y, lm.z]

    return np.array(data).reshape(1, -1)

# =========================================================
#  PREDICT GESTURE
# =========================================================
def predict_gesture(frame):
    """
    Uses extracted landmarks → predicts:
    0–9, hello, thankyou, please, yes, no, help, stop
    """
    data = extract_landmarks(frame)
    if data is None:
        return None

    prediction = gesture_model.predict(data)
    return prediction[0]
