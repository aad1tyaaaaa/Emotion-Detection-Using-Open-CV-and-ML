import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model
model = load_model('emotion_model.hdf5')

# Emotion labels
emotion_labels = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

# Load face detector
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')