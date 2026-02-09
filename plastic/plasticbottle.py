from ultralytics import YOLO
import cv2
import serial
import time
import serial.tools.list_ports

# ============================
# AUTO DETECT ESP32 / ARDUINO
# ============================
ports = serial.tools.list_ports.comports()
arduino_port = None

for p in ports:
    if "USB" in p.description or "CH340" in p.description or "CP210" in p.description or "Arduino" in p.description:
        arduino_port = p.device

if arduino_port is None:
    print("ESP32 / Arduino tidak ditemukan!")
    exit()

print("ESP32 ditemukan di", arduino_port)
arduino = serial.Serial()
arduino.port = arduino_port
arduino.baudrate = 115200
arduino.timeout = 1
arduino.open()
time.sleep(2)

# ============================
# LOAD YOLO MODEL
# ============================
model = YOLO(r"C:\Users\ASUS\Documents\TUGAS\Random project\paperdetection\plastic\best.pt")

# Lihat nama class
print("Class model:", model.names)

# ============================
# CAMERA
# ============================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# ============================
# SETTING
# ============================
DETECTION_TIME = 3     # detik scanning
CONF = 0.6
TRIGGER_DELAY = 6     # delay setelah servo buka

waiting_for_object = True
start_time = None
plastic_frames = 0
total_frames = 0

# ============================
# LOOP
# ============================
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
            label = model.names[cls]

            # ===== FILTER BOTOL PLASTIK =====
            if label == "plastic-bottle" and conf > CONF:
                detected = True

    # ===== MODE 1: MENUNGGU BOTOL =====
    if waiting_for_object:
        if detected:
            start_time = time.time()
            waiting_for_object = False
            plastic_frames = 0
            total_frames = 0
            print("Botol plastik terdeteksi → mulai scan")

        cv2.putText(frame, "Waiting for plastic bottle...",
                    (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)

    # ===== MODE 2: SCANNING =====
    else:
        total_frames += 1
        if detected:
            plastic_frames += 1

        elapsed = time.time() - start_time
        sisa = int(DETECTION_TIME - elapsed)

        cv2.putText(frame, f"Scanning {sisa}s",
                    (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

        # ===== WAKTU HABIS =====
        if elapsed >= DETECTION_TIME:
            ratio = plastic_frames / total_frames if total_frames else 0

            print(f"Plastic ratio = {int(ratio*100)}%")

            if ratio > 0.3:
                print("VALID BOTOL PLASTIK → SERVO OPEN")
                arduino.write(b'O')
                time.sleep(TRIGGER_DELAY)
            else:
                print("Bukan botol plastik → tidak buka")

            # Reset
            waiting_for_object = True
            print("Reset → tunggu botol berikutnya\n")

    cv2.imshow("AI Plastic Sorter", results[0].plot())

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
