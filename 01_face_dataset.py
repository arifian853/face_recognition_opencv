import cv2
import os
import re
import sys

print("\n" + "="*50)
print("FACE DATASET CAPTURE PROGRAM")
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

# Find working camera
camera_index = find_working_camera()
if camera_index is None:
    print("[ERROR] Exiting program - no camera available")
    sys.exit(1)

print(f"\n[INFO] Using camera index: {camera_index}")
print("[INFO] Initializing camera...")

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

print("\n[INFO] Loading face detector...")
face_detector = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

if face_detector.empty():
    print("[ERROR] Failed to load haarcascade_frontalface_default.xml")
    print("[ERROR] Make sure the file exists in the current directory")
    cam.release()
    sys.exit(1)

print("[INFO] Face detector loaded successfully!")

# For each person, enter one numeric face id
directory = 'dataset/'

# Create directory if not exists
if not os.path.exists(directory):
    print(f"\n[INFO] Creating directory: {directory}")
    os.makedirs(directory)

print("\n" + "-"*50)
face_name = input('Enter user name and press <return> ==> ')
face_id = input("Enter user ID (numeric) ==> ")

print("-"*50)

# Validate inputs
if not face_name or not face_id:
    print("[ERROR] Name and ID cannot be empty!")
    cam.release()
    sys.exit(1)

try:
    face_id = int(face_id)
except ValueError:
    print("[ERROR] ID must be a number!")
    cam.release()
    sys.exit(1)

print(f"\n[INFO] Capturing faces for: {face_name} (ID: {face_id})")
print("[INFO] Initializing face capture. Look at the camera and wait...")
print("[INFO] Press 'ESC' to exit early")
print("[INFO] Will capture 30 face samples automatically\n")

# Initialize individual sampling face count
count = 0
frame_count = 0
no_face_count = 0

while True:
    frame_count += 1
    ret, img = cam.read()
    
    if not ret:
        print(f"\n[WARNING] Failed to read frame {frame_count}")
        continue
    
    img = cv2.flip(img, 1)  # flip video image vertically
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        no_face_count += 1
        if no_face_count % 30 == 0:  # Print every 30 frames without face
            print(f"[WARNING] No face detected for {no_face_count} frames. Please position your face in front of camera.")
    else:
        no_face_count = 0  # Reset counter when face is found

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
        count += 1
        
        # Save the captured image into the datasets folder
        filename = f"{face_name}.{face_id}.{count}.jpg"
        filepath = os.path.join(directory, filename)
        cv2.imwrite(filepath, gray[y:y+h, x:x+w])
        
        print(f"[INFO] Captured sample {count}/30 - Saved as: {filename}")
        
        # Add text overlay on image
        cv2.putText(img, f"Capturing: {count}/30", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(img, f"User: {face_name}", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow('Face Capture - Press ESC to exit', img)

    k = cv2.waitKey(100) & 0xff
    if k == 27:  # Press 'ESC' for exiting video
        print("\n[INFO] ESC pressed - stopping capture")
        break
    elif count >= 30:  # Take 30 face sample and stop video
        print(f"\n[INFO] Successfully captured {count} face samples!")
        break

# Do a bit of cleanup
print("\n[INFO] Exiting program and cleaning up...")
cam.release()
cv2.destroyAllWindows()
print("[INFO] Done! You can now run 02_face_training.py")
print("="*50 + "\n")