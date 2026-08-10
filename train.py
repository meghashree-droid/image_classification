import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10


# ==========================================
# Project Settings
# ==========================================

MODEL_PATH = "model/image_classifier.keras"

CLASS_NAMES = [
    "Airplane",
    "Automobile",
    "Bird",
    "Cat",
    "Deer",
    "Dog",
    "Frog",
    "Horse",
    "Ship",
    "Truck"
]

# Create model directory
os.makedirs("model", exist_ok=True)


# ==========================================
# Load CIFAR-10 Dataset
# ==========================================

print("=" * 60)
print("AI IMAGE CLASSIFICATION - MODEL TRAINING")
print("=" * 60)

print("\nLoading CIFAR-10 dataset...")

(x_train, y_train), (x_test, y_test) = cifar10.load_data()

print("Training images:", x_train.shape)
print("Testing images:", x_test.shape)


# ==========================================
# Image Preprocessing
# ==========================================

print("\nPreprocessing images...")

# Convert pixel values from 0-255 to 0-1
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Convert labels from shape (n, 1) to (n,)
y_train = y_train.flatten()
y_test = y_test.flatten()

print("Image normalization completed.")


# ==========================================
# Build CNN Model
# ==========================================

print("\nBuilding CNN model...")

model = models.Sequential([
    
    layers.Input(shape=(32, 32, 3)),

    # Convolution Block 1
    layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),

    # Convolution Block 2
    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),

    # Convolution Block 3
    layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),

    # Classification layers
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(10, activation="softmax")
])


# ==========================================
# Compile Model
# ==========================================

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ==========================================
# Train Model
# ==========================================

print("\nStarting model training...")

history = model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.1,
    verbose=1
)


# ==========================================
# Evaluate Model
# ==========================================

print("\nEvaluating model on test data...")

test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test,
    verbose=0
)

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

print(f"Test Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy * 100:.2f}%")


# ==========================================
# Save Model
# ==========================================

model.save(MODEL_PATH)

print("\nModel saved successfully!")
print(f"Location: {MODEL_PATH}")


# ==========================================
# Save Training Graph
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.tight_layout()

plt.savefig("model/training_accuracy.png")

plt.close()


# ==========================================
# Final Output
# ==========================================

print("\nTraining completed successfully!")
print("=" * 60)