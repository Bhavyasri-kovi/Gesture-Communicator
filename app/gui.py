import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk
from tkinter import messagebox
from PIL import Image, ImageTk
import mediapipe as mp
import pyttsx3
import tensorflow as tf
import joblib
import sys
import os

# ---------------------------------------------------------
# PATH SETUP
# ---------------------------------------------------------
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from preprocess import preprocess_image
from gesture_predictor import predict_gesture, extract_landmarks

# ---------------------------------------------------------
# LOAD MODELS
# ---------------------------------------------------------
CNN_MODEL_PATH = os.path.join("..", "models", "asl_model.h5")
cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)

# ---------------------------------------------------------
# MEDIAPIPE SETUP
# ---------------------------------------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# ---------------------------------------------------------
# GUI WINDOW SETUP
# ---------------------------------------------------------
window = tk.Tk()
window.title("Gesture Communicator")
window.geometry("900x650")
window.configure(bg="#1e1e1e")

style = ttk.Style()
style.configure("TButton", font=("Arial", 12), padding=6)

# ---------------------------------------------------------
# GLOBAL VARIABLES
# ---------------------------------------------------------
camera_running = False
cap = None
final_text = ""
last_added = ""
stable_count = 0
STABILITY_LIMIT = 5

# Cooldown to prevent repeated letters
cooldown = False
cooldown_frames = 15
cooldown_counter = 0

text_var = tk.StringVar()

# ---------------------------------------------------------
# TEXT TO SPEECH
# ---------------------------------------------------------
def speak_text():
    text = final_text.strip()
    if text:
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()

# ---------------------------------------------------------
# WORD AUTO BUILDER
# ---------------------------------------------------------
def auto_word_builder(text):
    dictionary = {
        "hello": "hello",
        "yes": "yes",
        "no": "no",
        "please": "please",
        "thankyou": "thankyou",
        "stop": "stop",
        "help": "help"
    }
    for word in dictionary:
        if word in text.replace(" ", "").lower():
            return dictionary[word]
    return text

# ---------------------------------------------------------
# CLEAR TEXT
# ---------------------------------------------------------
def clear_text():
    global final_text, last_added
    final_text = ""
    last_added = ""
    text_var.set("")

# ---------------------------------------------------------
# STOP CAMERA
# ---------------------------------------------------------
def stop_camera():
    global camera_running, cap
    camera_running = False
    if cap:
        cap.release()
    cv2.destroyAllWindows()

# ---------------------------------------------------------
# START CAMERA
# ---------------------------------------------------------
def start_camera():
    global camera_running, cap, final_text, last_added, stable_count, cooldown, cooldown_counter

    if camera_running:
        messagebox.showinfo("Already Running", "Camera is already running.")
        return

    cap = cv2.VideoCapture(0)
    camera_running = True
    final_text = ""
    last_added = ""
    stable_count = 0
    cooldown = False
    cooldown_counter = 0
    text_var.set("")
    update_frame()

# ---------------------------------------------------------
# HAND CROPPER (Medium Crop)
# ---------------------------------------------------------
def crop_hand(frame, landmarks):
    h, w, _ = frame.shape
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]

    min_x, max_x = int(min(xs)), int(max(xs))
    min_y, max_y = int(min(ys)), int(max(ys))

    margin = 40
    min_x = max(min_x - margin, 0)
    min_y = max(min_y - margin, 0)
    max_x = min(max_x + margin, w)
    max_y = min(max_y + margin, h)

    return frame[min_y:max_y, min_x:max_x]

# ---------------------------------------------------------
# PREDICTION COMBINED (gesture + CNN)
# ---------------------------------------------------------
def predict_combined(frame, result):
    if not result.multi_hand_landmarks:
        return None

    # Gesture model first
    gesture_pred = predict_gesture(frame)
    if gesture_pred is not None and gesture_pred.lower() != "nothing":
        return gesture_pred.lower()

    # CNN for alphabet
    landmarks = result.multi_hand_landmarks[0].landmark
    hand_img = crop_hand(frame, landmarks)

    if hand_img is None or hand_img.size == 0:
        return None

    processed = preprocess_image(hand_img)
    pred = cnn_model.predict(processed, verbose=0)[0]
    letter = chr(np.argmax(pred) + 65)

    return letter.lower()

# ---------------------------------------------------------
# UPDATE FRAME LOOP
# ---------------------------------------------------------
def update_frame():
    global camera_running, final_text, last_added, stable_count
    global cooldown, cooldown_counter

    if not camera_running:
        return

    ret, frame = cap.read()
    if not ret:
        return

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)

    # DRAW LANDMARKS
    if result.multi_hand_landmarks:
        for lm in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

    # GET PREDICTION
    pred = predict_combined(frame, result)

    # -----------------------------
    # STABILITY + COOLDOWN + TEXT
    # -----------------------------
    if pred is not None:

        if cooldown:
            cooldown_counter += 1
            if cooldown_counter > cooldown_frames:
                cooldown = False
                cooldown_counter = 0
            window.after(10, update_frame)
            return

        if pred == last_added:
            stable_count += 1
        else:
            last_added = pred
            stable_count = 0

        if stable_count >= STABILITY_LIMIT:

            if len(pred) == 1:
                final_text += pred
            else:
                final_text += " " + pred + " "

            final_text = auto_word_builder(final_text)
            text_var.set(final_text)

            cooldown = True
            cooldown_counter = 0
            stable_count = 0

    # SHOW FRAME
    display_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = ImageTk.PhotoImage(Image.fromarray(display_frame))
    video_label.configure(image=img)
    video_label.image = img

    window.after(10, update_frame)

# ---------------------------------------------------------
# GUI ELEMENTS
# ---------------------------------------------------------
title = tk.Label(window, text="Gesture Communicator",
                 font=("Arial", 20, "bold"), bg="#1e1e1e", fg="white")
title.pack(pady=10)

video_label = tk.Label(window, bg="#1e1e1e")
video_label.pack()

output_entry = tk.Entry(window, textvariable=text_var, font=("Arial", 18),
                        width=30, justify="center")
output_entry.pack(pady=20)

button_frame = tk.Frame(window, bg="#1e1e1e")
button_frame.pack(pady=10)

ttk.Button(button_frame, text="Start", command=start_camera).grid(row=0, column=0, padx=10)
ttk.Button(button_frame, text="Stop", command=stop_camera).grid(row=0, column=1, padx=10)
ttk.Button(button_frame, text="Clear", command=clear_text).grid(row=0, column=2, padx=10)
ttk.Button(button_frame, text="Speak", command=speak_text).grid(row=0, column=3, padx=10)

# ---------------------------------------------------------
# RUN GUI
# ---------------------------------------------------------
window.mainloop()
