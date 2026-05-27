import cv2
import numpy as np
from tensorflow.keras.models import load_model
from collections import deque

# Load model
model = load_model('emotion_model.hdf5')

# Labels
emotion_labels = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

# Face detector
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Start camera
cap = cv2.VideoCapture(0)

emotion_window = deque(maxlen=10)

while True:
    ret, frame = cap.read()
    
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48,48))

        if roi_gray.size != 0:
            roi = roi_gray.astype('float') / 255.0
            roi = np.reshape(roi, (1,48,48,1))

            prediction = model.predict(roi)[0]
            confidence = np.max(prediction)
            
            if confidence < 0.60:
                label = "Neutral"
            else:
                maxindex = int(np.argmax(prediction))
                emotion = emotion_labels[maxindex]
                emotion_window.append(emotion)
                label = max(set(emotion_window), key=emotion_window.count)

            cv2.putText(frame, label, (x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,0,0), 2)

        cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2)

    cv2.imshow('Emotion Detector', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()