from ultralytics import YOLO
import cv2

# Load model hasil training
model = YOLO(r"C:\Users\ASUS\Documents\TUGAS\Random project\paperdetection\best.pt")

# Buka webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Deteksi dengan YOLO
    results = model(frame, conf=0.5)

    # Gambar hasil deteksi
    annotated_frame = results[0].plot()

    cv2.imshow("YOLO Realtime - Paper Trash", annotated_frame)

    # Tekan q untuk keluar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
