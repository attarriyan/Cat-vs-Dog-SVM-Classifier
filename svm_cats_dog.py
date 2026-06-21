import os
import cv2
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

folder_name = os.listdir("archive")[0]
dataset_path = os.path.join("archive", folder_name)

images = []
labels = []

for file in os.listdir(dataset_path):

    if not file.endswith(".jpg"):
        continue

    img_path = os.path.join(dataset_path, file)

    img = cv2.imread(img_path)

    if img is None:
        continue

    img = cv2.resize(img, (64, 64))

    images.append(img.flatten())

    if file.startswith("cat"):
        labels.append(0)
    elif file.startswith("dog"):
        labels.append(1)

print("Images Loaded:", len(images))

X = np.array(images)
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training SVM...")

model = SVC(kernel="linear")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy * 100)