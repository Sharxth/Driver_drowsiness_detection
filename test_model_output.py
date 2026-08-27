import numpy as np
from tensorflow.keras.models import load_model
import cv2

model = load_model('model.h5')
img_size = 24

# Test on a closed eye image
img = cv2.imread('closed/s0001_00003_0_0_0_0_0_01.png', cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (img_size, img_size))
img = img.reshape(1, img_size, img_size, 1) / 255.0

prediction = model.predict(img)
print("Prediction:", prediction)
