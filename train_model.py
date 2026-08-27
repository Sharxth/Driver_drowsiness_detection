# train_model.py
# CNN model for driver drowsiness detection (Open vs Closed eyes)

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import cv2

# ----------------------------
# Step 1: Load preprocessed data
# ----------------------------
X = np.load('X.npy')
y = np.load('y.npy')
print("✅ Data loaded:", X.shape, y.shape)

# ----------------------------
# Step 2: Split into train/test
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# ----------------------------
# Step 3: Image augmentation
# ----------------------------
datagen = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.1,
    horizontal_flip=True
)
datagen.fit(X_train)

# ----------------------------
# Step 4: Build CNN model
# ----------------------------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(24, 24, 1)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')  # binary classification
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# ----------------------------
# Step 5: Train the model
# ----------------------------
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=64),
    epochs=10,               # you can increase epochs for better accuracy
    validation_data=(X_test, y_test)
)

# ----------------------------
# Step 6: Evaluate the model
# ----------------------------
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"\n✅ Test Accuracy: {test_acc*100:.2f}%")

# Plot accuracy and loss
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='train acc')
plt.plot(history.history['val_accuracy'], label='val acc')
plt.legend()
plt.title('Accuracy')

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='train loss')
plt.plot(history.history['val_loss'], label='val loss')
plt.legend()
plt.title('Loss')
plt.show()

# ----------------------------
# Step 7: Save the model
# ----------------------------
model.save('model.h5')
print("✅ Model saved as model.h5")

# ----------------------------
# Step 8: Test prediction on one sample image (optional)
# ----------------------------
# img = cv2.imread('open/open1.jpg', cv2.IMREAD_GRAYSCALE)
# img = cv2.resize(img, (24,24))
# img = img.reshape(1,24,24,1)/255.0
# prediction = model.predict(img)
# print("Prediction:", "Open" if prediction[0][0] < 0.5 else "Closed")
