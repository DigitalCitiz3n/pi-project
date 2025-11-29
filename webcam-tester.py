import cv2

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

ret, frame = cap.read()
cap.release()

if not ret:
    print("Failed to capture image")
    exit()

# Increase brightness by multiplying pixel values
brightness_factor = 1.3   # Try 1.3 → 2.5 depending on how dark
brighter = cv2.convertScaleAbs(frame, alpha=brightness_factor, beta=0)

cv2.imwrite("capture_bright.jpg", brighter)
print("Saved as capture_bright.jpg")

