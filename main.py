import cv2 as cv
import numpy as np
import time
import textwrap

from csv_logger import initialize_csv, log_detection
from csv_logger import REPORT_INTERVAL, CSV_FILE

# ==========================
# CONFIGURARE
# ==========================

CAMERA_INDEX = 0

GREEN = (0, 255, 0)
BLUE = (255, 120, 0)
RED = (0, 0, 255)
WHITE = (255, 255, 255)

# ==========================
# DETECTOR ARUCO
# ==========================

aruco_dict = cv.aruco.getPredefinedDictionary(
    cv.aruco.DICT_6X6_250
)

aruco_detector = cv.aruco.ArucoDetector(
    aruco_dict,
    cv.aruco.DetectorParameters()
)

# ==========================
# DETECTOR QR
# ==========================

qr_detector = cv.QRCodeDetector()

# ==========================
# FUNCTII PENTRU AFISARE
# ==========================

def draw_label(frame, text, x, y, color):

    font = cv.FONT_HERSHEY_SIMPLEX
    scale = 0.5

    (w, h), baseline = cv.getTextSize(
        text, font, scale, 1
    )

    height, width = frame.shape[:2]

    x = max(0, min(x, width - w - 10))
    y = max(h + 5, min(y, height - baseline - 5))

    cv.rectangle(
        frame,
        (x, y - h - 5),
        (x + w + 10, y + baseline + 3),
        color,
        -1
    )

    cv.putText(
        frame,
        text,
        (x + 5, y),
        font,
        scale,
        WHITE,
        1,
        cv.LINE_AA
    )


def panel_text(panel, text, y, color=WHITE, scale=0.55):

    cv.putText(
        panel,
        text,
        (15, y),
        cv.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        1,
        cv.LINE_AA
    )


# ==========================
# INITIALIZARE
# ==========================

initialize_csv()

camera = cv.VideoCapture(CAMERA_INDEX, cv.CAP_V4L2)

if not camera.isOpened():
    camera.release()
    raise SystemExit("Camera nu poate fi deschisa!")

saved_detections = 0
ignored_detections = 0

read_codes = set()
last_qr = ""

fps = 0.0
previous_time = time.perf_counter()

print("====================================")
print(" KR260 - COMPUTER VISION")
print("====================================")
print("Detector ArUco activ")
print("Detector QR activ")
print("Jurnal CSV activ")
print(f"Interval raportare: {REPORT_INTERVAL} secunde")
print("Apasati Q pentru oprire.")

# ==========================
# BUCLA PRINCIPALA
# ==========================

try:

    while True:

        ret, frame = camera.read()

        if not ret:
            print("Eroare la citirea camerei!")
            break

        height, width = frame.shape[:2]

        # Prelucrarea imaginii
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        # Detectam ArUco si QR inainte de desenare
        corners, ids, rejected = aruco_detector.detectMarkers(gray)

        qr_data, qr_points, _ = qr_detector.detectAndDecode(frame)

        aruco_count = len(ids) if ids is not None else 0
        qr_detected = bool(qr_data)

        # ==========================
        # PROCESARE ARUCO
        # ==========================

        if ids is not None:

            for marker_corners, marker_id in zip(
                corners, ids.flatten()
            ):

                marker_id = int(marker_id)

                points = marker_corners.reshape(4, 2)

                center_x = int(points[:, 0].mean())
                center_y = int(points[:, 1].mean())

                # Jurnalizare CSV
                if log_detection(
                    marker_id, center_x, center_y
                ):
                    saved_detections += 1
                else:
                    ignored_detections += 1

                # Contur marker
                cv.polylines(
                    frame,
                    [points.astype(np.int32)],
                    True,
                    GREEN,
                    2
                )

                # Centrul markerului
                cv.circle(
                    frame,
                    (center_x, center_y),
                    5,
                    RED,
                    -1
                )

                min_x = int(points[:, 0].min())
                min_y = int(points[:, 1].min())
                max_y = int(points[:, 1].max())

                draw_label(
                    frame,
                    f"ArUco ID: {marker_id}",
                    min_x,
                    min_y - 8,
                    (0, 120, 0)
                )

                draw_label(
                    frame,
                    f"X: {center_x} | Y: {center_y}",
                    min_x,
                    max_y + 23,
                    (0, 0, 0)
                )

        # ==========================
        # PROCESARE QR
        # ==========================

        if qr_detected:

            last_qr = qr_data

            if qr_points is not None:

                qr_points = qr_points.reshape(-1, 2).astype(
                    np.int32
                )

                qr_x = int(qr_points[:, 0].mean())
                qr_y = int(qr_points[:, 1].mean())

                cv.polylines(
                    frame,
                    [qr_points],
                    True,
                    BLUE,
                    3
                )

                cv.circle(
                    frame,
                    (qr_x, qr_y),
                    5,
                    RED,
                    -1
                )

                draw_label(
                    frame,
                    f"QR | X: {qr_x} Y: {qr_y}",
                    int(qr_points[:, 0].min()),
                    int(qr_points[:, 1].min()) - 8,
                    (180, 90, 0)
                )

            # Afisam fiecare continut distinct o singura data

            if qr_data not in read_codes:

                read_codes.add(qr_data)

                print("\n--- COD QR CITIT ---")
                print(f"Continut: {qr_data}")
                print("--------------------")

        # ==========================
        # CALCUL FPS
        # ==========================

        current_time = time.perf_counter()
        elapsed = current_time - previous_time
        previous_time = current_time

        if elapsed > 0:

            instant_fps = 1.0 / elapsed

            if fps == 0:
                fps = instant_fps
            else:
                fps = fps * 0.9 + instant_fps * 0.1

        # ==========================
        # PANOU DE STATISTICI
        # ==========================

        panel_height = max(height, 480)

        panel = np.full(
            (panel_height, 350, 3),
            (30, 30, 30),
            dtype=np.uint8
        )

        panel_text(panel, "KR260 - COMPUTER VISION", 30, WHITE, 0.7)

        cv.line(panel, (15, 45), (335, 45), WHITE, 1)

        panel_text(panel, f"FPS: {fps:.1f}", 75)
        panel_text(panel, f"ArUco detectate: {aruco_count}", 110, GREEN)

        panel_text(
            panel,
            f"QR citit: {'DA' if qr_detected else 'NU'}",
            145,
            BLUE
        )

        panel_text(
            panel,
            f"Salvate CSV: {saved_detections}",
            180,
            GREEN
        )

        panel_text(
            panel,
            f"Duplicate ignorate: {ignored_detections}",
            215
        )

        panel_text(
            panel,
            f"Interval: {REPORT_INTERVAL} secunde",
            250
        )

        panel_text(
            panel,
            f"Coduri QR distincte: {len(read_codes)}",
            285
        )

        cv.line(panel, (15, 305), (335, 305), WHITE, 1)

        panel_text(panel, "Ultimul QR citit:", 330, BLUE)

        # Impartim continutul QR pe mai multe randuri

        qr_display = last_qr if last_qr else "Niciun cod QR"

        qr_display = qr_display.encode(
            "ascii", errors="replace"
        ).decode("ascii")

        lines = textwrap.wrap(qr_display, width=28)

        if len(lines) > 4:
            lines = lines[:4]
            lines[-1] = lines[-1][:25] + "..."

        for index, line in enumerate(lines):

            panel_text(
                panel,
                line,
                355 + index * 23,
                WHITE,
                0.5
            )

        panel_text(
            panel,
            "Q = Oprire aplicatie",
            panel_height - 15
        )

        # Combinam camera cu panoul lateral

        if height < panel_height:

            frame = cv.copyMakeBorder(
                frame,
                0,
                panel_height - height,
                0,
                0,
                cv.BORDER_CONSTANT,
                value=(0, 0, 0)
            )

        final_image = np.hstack((frame, panel))

        cv.imshow(
            "KR260 - Computer Vision",
            final_image
        )

        key = cv.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:
            break

finally:

    camera.release()
    cv.destroyAllWindows()

# ==========================
# REZULTATE FINALE
# ==========================

print("\n========== REZULTATE FINALE ==========")
print(f"Salvari CSV: {saved_detections}")
print(f"Duplicate ignorate: {ignored_detections}")
print(f"Coduri QR distincte: {len(read_codes)}")
print(f"Fisier CSV: {CSV_FILE}")
print("Program oprit!")
print("=====================================")
