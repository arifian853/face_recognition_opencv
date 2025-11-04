import cv2
import numpy as np
import os
import sys

print("\n" + "="*50)
print("FACE RECOGNITION PROGRAM")
print("="*50)

# Function to probe and find working camera
def find_working_camera(max_cameras=3):
    print("\n[INFO] Probing for available cameras...")
    for index in range(max_cameras):
        print(f"[INFO] Trying camera index {index}...", end=" ")
        cap = cv2.VideoCapture(index)
        
        if cap.isOpened():
            # Try to read a frame to verify it actually works
            ret, frame = cap.read()
            if ret and frame is not None:
                print(f"✓ Camera {index} is working!")
                cap.release()
                return index
            else:
                print(f"✗ Camera {index} opened but cannot read frames")
                cap.release()
        else:
            print(f"✗ Camera {index} not available")
    
    print("\n[ERROR] No working camera found!")
    return None

print("\n[INFO] Loading face recognizer model...")
recognizer = cv2.face.LBPHFaceRecognizer_create()

trainer_file = 'trainer/trainer.yml'
if not os.path.exists(trainer_file):
    print(f"[ERROR] Training file not found: {trainer_file}")
    print("[ERROR] Please run 02_face_training.py first!")
    sys.exit(1)

recognizer.read(trainer_file)
print(f"[INFO] Model loaded from: {trainer_file}")

print("[INFO] Loading face cascade classifier...")
cascadePath = "haarcascade_frontalface_default.xml"
faceCascade = cv2.CascadeClassifier(cascadePath)

if faceCascade.empty():
    print(f"[ERROR] Failed to load {cascadePath}")
    print("[ERROR] Make sure the file exists in the current directory")
    sys.exit(1)

print("[INFO] Face cascade loaded successfully!")

font = cv2.FONT_HERSHEY_SIMPLEX

# Initialize dictionary for id and names
id_names = {}

# Get list of files in dataset directory
dataset_dir = 'dataset/'
if not os.path.exists(dataset_dir):
    print(f"[ERROR] Dataset directory not found: {dataset_dir}")
    print("[ERROR] Please run 01_face_dataset.py first!")
    sys.exit(1)

print(f"\n[INFO] Reading dataset from: {dataset_dir}")
files = os.listdir(dataset_dir)

# Process each file in dataset directory
file_count = 0
for file in files:
    if file.endswith('.jpg'):
        file_count += 1
        # Split filename to get id and name
        parts = file.split('.')
        if len(parts) >= 3:
            try:
                id = int(parts[1])  # Get id from filename
                name = parts[0]     # Get name from filename
                
                # Add id and name to dictionary
                if id not in id_names:
                    id_names[id] = name
                    print(f"[INFO] Found user: {name} (ID: {id})")
            except ValueError:
                print(f"[WARNING] Skipping invalid file: {file}")

if not id_names:
    print("[ERROR] No valid user data found in dataset!")
    print("[ERROR] Please run 01_face_dataset.py first!")
    sys.exit(1)

print(f"[INFO] Loaded {len(id_names)} users from {file_count} images")

# Sort id_names by id
id_names = dict(sorted(id_names.items()))

# Create names array based on id_names
names = ['None'] + [id_names[i] for i in range(1, len(id_names) + 1)]
print(f"[INFO] Recognition ready for users: {', '.join(names[1:])}")

# Find working camera
camera_index = find_working_camera()
if camera_index is None:
    print("[ERROR] Exiting program - no camera available")
    sys.exit(1)

print(f"\n[INFO] Using camera index: {camera_index}")
print("[INFO] Initializing camera for face recognition...")

# Initialize and start realtime video capture
cam = cv2.VideoCapture(camera_index)

# Reduce buffer to minimize lag
cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
cam.set(3, 640)  # set video width
cam.set(4, 480)  # set video height

if not cam.isOpened():
    print(f"[ERROR] Failed to open camera {camera_index}")
    sys.exit(1)

print("[INFO] Camera opened successfully!")
print(f"[INFO] Resolution: {int(cam.get(3))}x{int(cam.get(4))}")

# Define min window size to be recognized as a face
minW = 0.1 * cam.get(3)
minH = 0.1 * cam.get(4)

print(f"\n[INFO] Starting face recognition...")
print(f"[INFO] Minimum face size: {int(minW)}x{int(minH)} pixels")
print("[INFO] Press 'ESC' to exit\n")

frame_count = 0
recognition_count = 0
no_face_frames = 0

while True:
    frame_count += 1
    ret, img = cam.read()
    
    if not ret:
        print(f"\n[WARNING] Failed to read frame {frame_count}")
        continue
    
    img = cv2.flip(img, 1)  # Flip vertically
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = faceCascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(int(minW), int(minH))
    )

    if len(faces) == 0:
        no_face_frames += 1
        if no_face_frames % 100 == 0:  # Print every 100 frames
            print(f"[INFO] Frame {frame_count}: No face detected for {no_face_frames} frames")
    else:
        no_face_frames = 0

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

        id, confidence = recognizer.predict(gray[y:y+h, x:x+w])

        # Check if confidence is less than 100 ==> "0" is perfect match
        if confidence < 100:
            id_name = names[id]
            confidence_text = "{0}%".format(round(100 - confidence))
            recognition_count += 1
            
            # Log every 50 recognitions to avoid spam
            if recognition_count % 50 == 0:
                print(f"[INFO] Recognized: {id_name} (Confidence: {confidence_text}) - Total recognitions: {recognition_count}")
        else:
            id_name = "unknown"
            confidence_text = "{0}%".format(round(100 - confidence))

        cv2.putText(img, str(id_name), (x+5, y-5), font, 1, (255, 255, 255), 2)
        cv2.putText(img, str(confidence_text), (x+5, y+h-5), font, 1, (255, 255, 0), 1)

    # Add frame counter
    cv2.putText(img, f"Frame: {frame_count}", (10, 30), font, 0.6, (0, 255, 255), 1)

    cv2.imshow('Face Recognition - Press ESC to exit', img)

    k = cv2.waitKey(10) & 0xff
    if k == 27:  # Press 'ESC' for exiting video
        print("\n[INFO] ESC pressed - stopping recognition")
        break

# Do a bit of cleanup
print("\n[INFO] Exiting program and cleaning up...")
print(f"[INFO] Total frames processed: {frame_count}")
print(f"[INFO] Total recognitions: {recognition_count}")
cam.release()
cv2.destroyAllWindows()
print("[INFO] Done!")
print("="*50 + "\n")
