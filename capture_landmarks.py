import cv2
import mediapipe as mp
import os
import csv

# ---------------------------------------
# CONFIG
# ---------------------------------------
DATA_DIR = "gesture_data"

# ONLY the gestures you need to capture
GESTURES = [
    "0","1","2","3","4","5","6","7","8","9",
    "hello","thankyou","please","yes","no","help","stop"
]

# ---------------------------------------
# CREATE FOLDERS
# ---------------------------------------
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

for g in GESTURES:
    folder = os.path.join(DATA_DIR, g)
    if not os.path.exists(folder):
        os.makedirs(folder)

# ---------------------------------------
# MEDIAPIPE INITIALIZE
# ---------------------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
mp_draw = mp.solutions.drawing_utils

# ---------------------------------------
# SAVE LANDMARKS
# ---------------------------------------
def save_landmarks(landmarks, gesture_name):
    folder = os.path.join(DATA_DIR, gesture_name)
    filename = os.path.join(folder, f"{gesture_name}.csv")

    write_header = not os.path.exists(filename)

    with open(filename, "a", newline="") as f:
        writer = csv.writer(f)
        
        if write_header:
            header = []
            for i in range(21):
                header += [f"x{i}", f"y{i}", f"z{i}"]
            header.append("label")
            writer.writerow(header)

        row = []
        for lm in landmarks:
            row += [lm.x, lm.y, lm.z]

        row.append(gesture_name)
        writer.writerow(row)

# ---------------------------------------
# MAIN LOOP
# ---------------------------------------
cap = cv2.VideoCapture(0)
current_gesture = 0

print("\n==============================")
print("GESTURE DATA COLLECTION STARTED")
print("==============================")
print("Press C to capture sample")
print("Press N to go to NEXT gesture")
print("Press Q to quit\n")

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    gesture_name = GESTURES[current_gesture]

    # Display the gesture you must perform
    cv2.putText(frame, f"Gesture: {gesture_name}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

    # Draw landmarks if hand is detected
    if result.multi_hand_landmarks:
        for lm in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Capture Landmarks", frame)

    key = cv2.waitKey(1) & 0xFF

    # Capture sample
    if key == ord('c'):
        if result.multi_hand_landmarks:
            lm = result.multi_hand_landmarks[0].landmark
            save_landmarks(lm, gesture_name)
            print(f"Saved sample for gesture: {gesture_name}")

    # Move to next gesture
    elif key == ord('n'):
        current_gesture += 1
        if current_gesture >= len(GESTURES):
            print("\n🎉 All gestures collected!\n")
            break
        print(f"\n➡ Move to gesture: {GESTURES[current_gesture]}")

    # Quit capture
    elif key == ord('q'):
        print("Exiting…")
        break

cap.release()
cv2.destroyAllWindows()
