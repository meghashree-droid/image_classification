# AI Image Classification - Week 4

## Project Overview

This is my Week 4 Artificial Intelligence Internship project. I built an image classification application using Python, TensorFlow/Keras and Streamlit.

For this project, I used the CIFAR-10 dataset and trained a Convolutional Neural Network (CNN) to classify images into 10 different categories.

The application allows the user to upload an image and get the predicted class along with the prediction confidence and top predictions.

## Classes

The model can classify images into the following 10 categories:

- Airplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

## Features

- CIFAR-10 dataset
- Image preprocessing and normalization
- CNN model training
- Model evaluation
- Saved trained model
- Image upload interface
- Image prediction
- Prediction confidence
- Top prediction results
- Streamlit web application

## Technologies Used

- Python
- TensorFlow
- Keras
- Streamlit
- NumPy
- Pillow
- Matplotlib
- Scikit-learn

## Model Details

The model used in this project is a Convolutional Neural Network.

Input image size: 32 × 32 × 3

Number of classes: 10

Training images: 50,000

Testing images: 10,000

Test Accuracy: 74.11%

The trained model is saved as:

`model/image_classifier.keras`

## Project Structure

```text
week4task/
│
├── css/
│   └── style.css
│
├── model/
│   ├── image_classifier.keras
│   └── training_accuracy.png
│
├── venv/
│
├── app.py
├── README.md
├── report.txt
├── requirements.txt
└── train.py