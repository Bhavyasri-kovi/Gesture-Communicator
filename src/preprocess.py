import cv2
import numpy as np

def preprocess_image(img):
    """
    Preprocess cropped hand image into 64x64 RGB normalized tensor.
    """
    # Convert BGR → RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize to model’s expected size
    img = cv2.resize(img, (64, 64))

    # Normalize
    img = img.astype("float32") / 255.0

    # Shape (1, 64, 64, 3)
    img = np.expand_dims(img, axis=0)

    return img
