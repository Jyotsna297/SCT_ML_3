import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -----------------------------
# SETTINGS
# -----------------------------
DATASET_PATH = "dataset"

IMG_SIZE = 64                 # Smaller image = Faster training
MAX_IMAGES_PER_CLASS = 500    # 500 Cats + 500 Dogs

images = []
labels = []

# -----------------------------
# Load Images Function
# -----------------------------
def load_images(folder, label):

    count = 0

    for filename in os.listdir(folder):

        if count >= MAX_IMAGES_PER_CLASS:
            break

        image_path = os.path.join(folder, filename)

        image = cv2.imread(image_path)

        if image is None:
            continue

        try:
            image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        except:
            continue

        images.append(image.flatten())
        labels.append(label)

        count += 1

    print(f"Loaded {count} images from {folder}")


# -----------------------------
# Load Cat Images
# -----------------------------
load_images(os.path.join(DATASET_PATH, "Cat"), 0)

# -----------------------------
# Load Dog Images
# -----------------------------
load_images(os.path.join(DATASET_PATH, "Dog"), 1)

# -----------------------------
# Convert to NumPy Arrays
# -----------------------------
X = np.array(images)
y = np.array(labels)

print("\nTotal Images:", len(X))

# -----------------------------
# Train Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Images:", len(X_train))
print("Testing Images :", len(X_test))

# -----------------------------
# Train SVM
# -----------------------------
print("\nTraining SVM Model...")

model = SVC(kernel="linear")

model.fit(X_train, y_train)

print("Training Completed!")

# -----------------------------
# Prediction
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# Accuracy
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

# -----------------------------
# Classification Report
# -----------------------------
print("\nClassification Report\n")

print(classification_report(y_test, y_pred))

# -----------------------------
# Confusion Matrix
# -----------------------------
print("\nConfusion Matrix\n")

print(confusion_matrix(y_test, y_pred))

# -----------------------------
# Display Predictions
# -----------------------------
plt.figure(figsize=(12,8))

for i in range(6):

    image = X_test[i].reshape(IMG_SIZE, IMG_SIZE, 3)

    plt.subplot(2,3,i+1)

    plt.imshow(image)

    actual = "Cat" if y_test[i] == 0 else "Dog"
    predicted = "Cat" if y_pred[i] == 0 else "Dog"

    plt.title(f"Actual: {actual}\nPredicted: {predicted}")

    plt.axis("off")

plt.tight_layout()

plt.show()