# Face Detection using Haar Cascades with OpenCV and Matplotlib

## Aim

To write a Python program using OpenCV to perform the following image manipulations:  
i) Extract ROI from an image.  
ii) Perform face detection using Haar Cascades in static images.  
iii) Perform eye detection in images.  
iv) Perform face detection with label in real-time video from webcam.

## Software Required

- Anaconda - Python 3.7 or above  
- OpenCV library (`opencv-python`)  
- Matplotlib library (`matplotlib`)  
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm

### I) Load and Display Images

- Step 1: Import necessary packages: `numpy`, `cv2`, `matplotlib.pyplot`  
- Step 2: Load grayscale images using `cv2.imread()` with flag `0`  
- Step 3: Display images using `plt.imshow()` with `cmap='gray'`

### II) Load Haar Cascade Classifiers

- Step 1: Load face and eye cascade XML files 
### III) Perform Face Detection in Images

- Step 1: Define a function `detect_face()` that copies the input image  
- Step 2: Use `face_cascade.detectMultiScale()` to detect faces  
- Step 3: Draw white rectangles around detected faces with thickness 10  
- Step 4: Return the processed image with rectangles  

### IV) Perform Eye Detection in Images

- Step 1: Define a function `detect_eyes()` that copies the input image  
- Step 2: Use `eye_cascade.detectMultiScale()` to detect eyes  
- Step 3: Draw white rectangles around detected eyes with thickness 10  
- Step 4: Return the processed image with rectangles  

### V) Display Detection Results on Images

- Step 1: Call `detect_face()` or `detect_eyes()` on loaded images  
- Step 2: Use `plt.imshow()` with `cmap='gray'` to display images with detected regions highlighted  

### VI) Perform Face Detection on Real-Time Webcam Video

- Step 1: Capture video from webcam using `cv2.VideoCapture(0)`  
- Step 2: Loop to continuously read frames from webcam  
- Step 3: Apply `detect_face()` function on each frame  
- Step 4: Display the video frame with rectangles around detected faces  
- Step 5: Exit loop and close windows when ESC key (key code 27) is pressed  
- Step 6: Release video capture and destroy all OpenCV windows
## PROGRAM
  ```
  
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load images
img1 = cv2.imread('image_01.png', 0)
img2 = cv2.imread('image_02.png', 0)
img3 = cv2.imread('image_03.png', 0)

# Display images
images = [img1, img2, img3]

plt.figure(figsize=(15, 5))
for i, img in enumerate(images):
    plt.subplot(1, 3, i + 1)
    plt.imshow(img, cmap='gray')
    plt.title(f'Image {i + 1}')
    plt.axis('off')
plt.show()

# Extract ROI
img = cv2.imread('image_01.png')

if img is not None:
    roi = img[100:300, 100:300]

    plt.imshow(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    plt.title('Region of Interest')
    plt.axis('off')
    plt.show()

# Load Haar Cascade classifiers
face_cascade = cv2.CascadeClassifier(
    'haarcascade_frontalface_default.xml'
)

eye_cascade = cv2.CascadeClassifier(
    'haarcascade_eye.xml'
)

if face_cascade.empty() or eye_cascade.empty():
    raise IOError("Error loading Haar Cascade XML files")

# Face detection function
def detect_face(img):
    img_copy = img.copy()

    faces = face_cascade.detectMultiScale(
        img_copy,
        scaleFactor=1.1,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(
            img_copy,
            (x, y),
            (x+w, y+h),
            (255, 255, 255),
            3
        )

    return img_copy

# Eye detection function
def detect_eyes(img):
    img_copy = img.copy()

    eyes = eye_cascade.detectMultiScale(
        img_copy,
        scaleFactor=1.1,
        minNeighbors=5
    )

    for (x, y, w, h) in eyes:
        cv2.rectangle(
            img_copy,
            (x, y),
            (x+w, y+h),
            (255, 255, 255),
            3
        )

    return img_copy

# Face detection on static images
for i, img in enumerate(images):
    result = detect_face(img)

    plt.figure(figsize=(7, 5))
    plt.imshow(result, cmap='gray')
    plt.title(f'Face Detection - Image {i+1}')
    plt.axis('off')
    plt.show()

# Eye detection on static image
result = detect_eyes(img1)

plt.figure(figsize=(7, 5))
plt.imshow(result, cmap='gray')
plt.title('Eye Detection')
plt.axis('off')
plt.show()

# Real-time face detection using webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open webcam")

else:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Cannot receive frame")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5
        )

        for (x, y, w, h) in faces:
            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                'Face Detected',
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

        cv2.imshow('Real-Time Face Detection', frame)

        # Press ESC to exit
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

print("Face and Eye Detection Completed!")
```
## OUTPUT:
<img width="1091" height="883" alt="image" src="https://github.com/user-attachments/assets/0227cb69-e328-4b0f-8914-30d065a4f709" />

