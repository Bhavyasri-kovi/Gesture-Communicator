# 👐 Gesture Communicator

A real-time ASL (A–Z) gesture recognition system built using a CNN, OpenCV, and a simple Python GUI.  
The model predicts hand gestures from a webcam feed and displays the recognized character.

---

## 🚀 Features
- CNN trained on ASL A–Z gestures  
- ~96% validation accuracy  
- Real-time webcam detection  
- Clean Tkinter GUI  
- Lightweight preprocessing pipeline  

---

## 📂 Project Structure
Gesture-Communicator/
│── dataset/ # A–Z folders (not included in repo)
│── models/ # Saved model (asl_model.h5)
│── src/
│ ├── train_model.py
│ └── preprocess.py
│── app/
│ ├── gui.py
│ └── webcam_recognition.py
│── requirements.txt
│── README.md

---

## 🧠 Tech Stack
Python, TensorFlow, OpenCV, NumPy, Tkinter

---

## 🛠 Setup
1️⃣ Install dependencies  
pip install -r requirements.txt

2️⃣ Add ASL A–Z dataset to:
Gesture-Communicator/dataset/

3️⃣ (Optional) Train the model  
cd src
python train_model.py

---

## 🎥 Run Real-Time Detection
cd app
python webcam_recognition.py

Press **q** to exit webcam.

---

## 🖥️ Run GUI
cd app
python gui.py

---

## 📧 Contact
GitHub: Bhavyasri-kovi

