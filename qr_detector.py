import cv2
import numpy as np

# Pornirea camerei
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("EROARE: Camera nu poate fi deschisa!")
    raise SystemExit(1)

# Initializarea detectorului QR
qr_detector = cv2.QRCodeDetector()

# Memoria codurilor citite
read_codes = set()

print("Detectorul QR a pornit!")
print("Apasati Q pentru iesire.")

while True:

    ret, frame = cap.read()

    if not ret:
        print("EROARE: Cadrul nu poate fi citit!")
        break

    # Detectarea si citirea codului QR
    data, points, _ = qr_detector.detectAndDecode(frame)

    if data and points is not None:

        # Coordonatele colturilor
        points = points.reshape(-1, 2).astype(np.int32)

        # Desenarea conturului
        cv2.polylines(
            frame,
            [points],
            True,
            (0, 255, 0),
            3
        )

        # Calcularea centrului
        center_x = int(points[:, 0].mean())
        center_y = int(points[:, 1].mean())

        cv2.circle(
            frame,
            (center_x, center_y),
            5,
            (0, 0, 255),
            -1
        )

        # Afisarea rezultatului
        cv2.putText(
            frame,
            "COD QR CITIT",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Centru: ({center_x}, {center_y})",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        # Afisam continutul o singura data per rulare
        if data not in read_codes:

            read_codes.add(data)

            print("----------------------------")
            print("Cod QR detectat!")
            print(f"Continut: {data}")
            print(f"Centru X: {center_x}")
            print(f"Centru Y: {center_y}")
            print("----------------------------")

    else:

        cv2.putText(
            frame,
            "Cautare cod QR...",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

    cv2.imshow("KR260 - QR Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Program oprit!")
print(f"Total coduri QR distincte: {len(read_codes)}")
