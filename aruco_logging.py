
import cv2 as cv
import numpy as np
from csv_logger import initialize_csv, log_detection
from csv_logger import REPORT_INTERVAL, CSV_FILE

# Dictionarul ArUco utilizat de profesor
aruco_dict = cv.aruco.getPredefinedDictionary(
    cv.aruco.DICT_6X6_250
)

# Initializarea detectorului
detector = cv.aruco.ArucoDetector(
    aruco_dict,
    cv.aruco.DetectorParameters()
)

# Functie pentru afisarea textului cu fundal
def draw_label(frame, text, x, y, background):

    font = cv.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1

    (w, h), baseline = cv.getTextSize(
        text, font, scale, thickness
    )

    height, width = frame.shape[:2]

    x = max(0, min(x, width - w - 10))
    y = max(h + 5, min(y, height - baseline - 5))

    cv.rectangle(
        frame,
        (x, y - h - 5),
        (x + w + 10, y + baseline + 3),
        background,
        -1
    )

    cv.putText(
        frame,
        text,
        (x + 5, y),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv.LINE_AA
    )

# Initializam fisierul CSV
initialize_csv()

# Pornim camera USB
camera = cv.VideoCapture(0, cv.CAP_V4L2)

if not camera.isOpened():
    camera.release()
    raise SystemExit("Camera nu poate fi deschisa!")

# Contorizam raportarile
saved_detections = 0
ignored_detections = 0

print("Detector ArUco pornit!")
print("Jurnalizarea CSV este activa!")
print(f"Interval raportare: {REPORT_INTERVAL} secunde")
print("Apasati Q pentru oprire.")

try:
    while True:

        # Capturam imaginea
        ret, frame = camera.read()

        if not ret:
            print("Eroare la citirea camerei!")
            break

        # Convertim imaginea in tonuri de gri
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        # Detectam markerele
        corners, ids, rejected = detector.detectMarkers(gray)

        if ids is not None:

            for marker_corners, marker_id in zip(
                corners, ids.flatten()
            ):

                marker_id = int(marker_id)

                # Extragem cele patru colturi
                points = marker_corners.reshape(4, 2)

                # Calculam centrul
                center_x = int(points[:, 0].mean())
                center_y = int(points[:, 1].mean())

                # Salvam doar daca intervalul a expirat
                if log_detection(
                    marker_id, center_x, center_y
                ):
                    saved_detections += 1
                else:
                    ignored_detections += 1

                # Determinam limitele markerului
                min_x = int(points[:, 0].min())
                min_y = int(points[:, 1].min())
                max_y = int(points[:, 1].max())

                # Desenam conturul verde
                cv.polylines(
                    frame,
                    [points.astype(np.int32)],
                    True,
                    (0, 255, 0),
                    2
                )

                # Desenam punctul rosu in centru
                cv.circle(
                    frame,
                    (center_x, center_y),
                    5,
                    (0, 0, 255),
                    -1
                )

                # Afisam ID-ul
                draw_label(
                    frame,
                    f"ID: {marker_id}",
                    min_x,
                    min_y - 8,
                    (0, 120, 0)
                )

                # Afisam coordonatele
                draw_label(
                    frame,
                    f"X: {center_x} | Y: {center_y}",
                    min_x,
                    max_y + 23,
                    (0, 0, 0)
                )

        # Numarul markerelor vizibile
        count = len(ids) if ids is not None else 0

        draw_label(
            frame,
            f"Markere detectate: {count}",
            10,
            28,
            (30, 30, 30)
        )

        # Raportarile salvate
        draw_label(
            frame,
            f"Salvate CSV: {saved_detections}",
            10,
            55,
            (0, 120, 0)
        )

        # Raportarile ignorate
        draw_label(
            frame,
            f"Duplicate ignorate: {ignored_detections}",
            10,
            82,
            (0, 0, 150)
        )

        # Intervalul configurabil
        draw_label(
            frame,
            f"Interval: {REPORT_INTERVAL} secunde",
            10,
            109,
            (30, 30, 30)
        )

        # Afisam imaginea finala
        cv.imshow("KR260 - ArUco Logging", frame)

        # Oprirea programului
        if cv.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv.destroyAllWindows()

print("\nProgram oprit!")
print(f"Total salvari CSV: {saved_detections}")
print(f"Duplicate ignorate: {ignored_detections}")
print(f"Fisier CSV: {CSV_FILE}")
