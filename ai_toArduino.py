from ultralytics import YOLO
import cv2
import serial
import time
import serial.tools.list_ports

# === Cari Arduino otomatis ===
ports = serial.tools.list_ports.comports()
arduino_port = None

for p in ports:
    if "USB" in p.description or "CH340" in p.description or "Arduino" in p.description:
        arduino_port = p.device

if arduino_port is None:
    print("Arduino tidak ditemukan!")
    exit()

print("Arduino ditemukan di", arduino_port)
arduino = serial.Serial(arduino_port, 115200, timeout=1)
time.sleep(2)

# === Load YOLO ===
model = YOLO(r"C:\Users\ASUS\Documents\TUGAS\Random project\paperdetection\best.pt")

# FIX Kamera Windows
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

DETECTION_TIME = 3
CONF = 0.7
TRIGGER_DELAY = 6

waiting_for_object = True
start_time = None
paper_frames = 0
total_frames = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=CONF)

    detected = False
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            if model.names[cls] == "paper" and conf > CONF:
                detected = True

    # ===== MODE 1: MENUNGGU OBJEK =====
    if waiting_for_object:
        if detected:
            start_time = time.time()
            waiting_for_object = False
            paper_frames = 0
            total_frames = 0
            print("Paper muncul → mulai hitung 20 detik")

        cv2.putText(frame, "Waiting for paper...",
                    (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)

    # ===== MODE 2: SCANNING 20 DETIK =====
    else:
        total_frames += 1
        if detected:
            paper_frames += 1

        elapsed = time.time() - start_time
        sisa = int(DETECTION_TIME - elapsed)

        cv2.putText(frame, f"Scanning {sisa}s",
                    (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

        # ===== WAKTU HABIS =====
        if elapsed >= DETECTION_TIME:
            ratio = paper_frames / total_frames if total_frames else 0

            print(f"Paper ratio = {int(ratio*100)}%")

            if ratio > 0.3:
                print("VALID PAPER → SERVO OPEN")
                arduino.write(b'O')
                time.sleep(TRIGGER_DELAY)
            else:
                print("Bukan paper → tidak buka")

            # Reset ke mode tunggu
            waiting_for_object = True
            print("Reset → tunggu objek baru\n")

    cv2.imshow("AI Sorter", results[0].plot())

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
