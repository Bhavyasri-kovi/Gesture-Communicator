# ✨ Gesture Communicator

A real-time hand gesture and ASL alphabet recognition system built using **Deep Learning**, **MediaPipe**, and **Computer Vision**.  
The project converts hand gestures into text and speech through a clean and interactive **Tkinter GUI**.

---

## 🚀 Features

- **A–Z Alphabet Recognition** using a custom-trained CNN model  
- **Custom Gesture Recognition** (hello, yes, no, stop, please, thank you, help) using MediaPipe hand landmarks  
- **Hybrid Prediction System** combining CNN + ML landmark classifier  
- **Real-Time Webcam Detection** using OpenCV  
- **Text-to-Speech Output** using pyttsx3  
- **Simple and Clean GUI** for gesture translation  

---

## 🛠️ Tech Stack

- **Python**
- **TensorFlow / Keras**
- **MediaPipe**
- **OpenCV**
- **Scikit-learn**
- **NumPy**
- **Tkinter**
- **pyttsx3**

---

## 📂 Project Structure

```
Gesture-Communicator/
│
├── app/
│   ├── gui.py
│   ├── webcam_recognition.py
│
├── src/
│   ├── preprocess.py
│   ├── train_model.py
│
├── models/
│   ├── asl_model.h5
│
├── gesture_model.pkl
├── gesture_predictor.py
├── capture_landmarks.py
├── train_gesture_classifier.py
├── test_gesture_predict.py
├── test_mediapipe.py
├── dataset_reduce.py
├── requirements.txt
└── README.md
```

---

## ▶️ How to Run

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Start the GUI:
```bash
cd app
python gui.py
```

Your webcam will open and start recognizing gestures in real time.

---

## 🎯 What This Project Demonstrates

- End-to-end ML pipeline  
- Deep learning model training  
- Real-time computer vision  
- Hand landmark-based gesture classification  
- GUI application development  
- Integration of CV + ML + speech synthesis  

---

## 🔮 Future Improvements

- Support for dynamic (moving) gestures  
- Sentence formation  
- Multi-hand recognition  
- On-screen keyboard integration  

---

## 👩‍💻 About the Project

This project is built to explore practical applications of machine learning in accessibility, combining computer vision, deep learning, and GUI development to translate hand gestures into meaningful communication.

