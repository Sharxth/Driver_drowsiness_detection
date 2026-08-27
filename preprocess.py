import os
import cv2
import numpy as np
import random
from sklearn.model_selection import train_test_split

# ----------------------------
# Step 1: Dataset Path
# ----------------------------
data_dir = '/Users/jagadishkalshetty/Documents/DriverDrowsiness'  # 👈 change <yourname>
categories = ['open', 'closed']
img_size = 24

# ----------------------------
# Step 2: Load and Label Images
# ----------------------------
data = []

for category in categories:
    path = os.path.join(data_dir, category)
    label = categories.index(category)  # open=0, closed=1
    
    for img_name in os.listdir(path):
        img_path = os.path.join(path, img_name)
        try:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (img_size, img_size))
            data.append([img, label])
        except Exception as e:
            print("Error loading:", img_name)

# ----------------------------
# Step 3: Shuffle Data
# ----------------------------
random.shuffle(data)

# ----------------------------
# Step 4: Separate Features & Labels
# ----------------------------
X = []
y = []

for features, label in data:
    X.append(features)
    y.append(label)

X = np.array(X).reshape(-1, img_size, img_size, 1)
y = np.array(y)

# ----------------------------
# Step 5: Normalize and Split
# ----------------------------
X = X / 255.0
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# ----------------------------
# Step 6: Save for Later
# ----------------------------
np.save('X.npy', X)
np.save('y.npy', y)

print("✅ Dataset processed successfully!")
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)
