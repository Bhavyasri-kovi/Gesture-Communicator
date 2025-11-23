import cv2
from gesture_predictor import predict_gesture

cap = cv2.VideoCapture(0)

print("Show a gesture (hello, yes, stop, etc). Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    prediction = predict_gesture(frame)

    if prediction is not None:
        print("Detected:", prediction)

    cv2.imshow("Gesture Model Test", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
