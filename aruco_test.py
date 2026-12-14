import cv2
import csv
from pathlib import Path
from datetime import datetime

# Configurare
CAMERA_INDEX = 0
TOTAL_FRAMES = 20

MARKER_ID = int(input("Introduceti ID-ul markerului folosit: "))

# Directoare pentru rezultate
BASE_DIR = Path(__file__).resolve().parent
session = datetime.now().strftime("%Y%m%d_%H%M%S")

frames_dir = BASE_DIR / "test_frames" / session
results_dir = BASE_DIR / "test_results" / session

frames_dir.mkdir(parents=True, exist_ok=True)
results_dir.mkdir(parents=True, exist_ok=True)

csv_path = results_dir / "test_report.csv"

# Configurare ArUco
dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_6X6_250
)

parameters = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(dictionary, parameters)

# Pornirea camerei
cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print("EROARE: Camera nu poate fi deschisa!")
    raise SystemExit(1)

frame_number = 0
passed = 0

try:
    with open(csv_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "frame",
            "expected_count",
            "detected_count",
            "expected_ids",
            "detected_ids",
            "result",
            "timestamp",
            "image"
        ])

        while frame_number < TOTAL_FRAMES:

            ret, frame = cap.read()

            if not ret:
                print("EROARE: Cadrul nu poate fi citit!")
                break

            current = frame_number + 1

            # Rezultatul asteptat
            if 6 <= current <= 10 or 16 <= current <= 20:
                expected_ids = [MARKER_ID]
                instruction = "PREZENTATI MARKERUL"
            else:
                expected_ids = []
                instruction = "RETRAGETI MARKERUL"

            # Detectare ArUco
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            corners, ids, rejected = detector.detectMarkers(gray)

            detected_ids = []

            if ids is not None:
                detected_ids = sorted(ids.flatten().tolist())

            # Imagine pentru afisare
            display = frame.copy()

            if ids is not None:
                cv2.aruco.drawDetectedMarkers(
                    display, corners, ids
                )

            cv2.rectangle(
                display, (0, 0),
                (display.shape[1], 120),
                (0, 0, 0), -1
            )

            cv2.putText(
                display,
                f"Cadru: {current}/{TOTAL_FRAMES}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2
            )

            cv2.putText(
                display,
                instruction,
                (10, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 255), 2
            )

            cv2.putText(
                display,
                f"Markere detectate: {len(detected_ids)}",
                (10, 79),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2
            )

            cv2.putText(
                display,
                "SPACE = Salvare | Q = Iesire",
                (10, 106),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 255), 1
            )

            cv2.imshow("KR260 - ArUco Test", display)

            key = cv2.waitKey(1) & 0xFF

            # Salvarea cadrului
            if key == 32:

                result = (
                    "PASS"
                    if detected_ids == expected_ids
                    else "FAIL"
                )

                image_name = f"frame_{current:02d}.png"
                image_path = frames_dir / image_name

                if not cv2.imwrite(str(image_path), frame):
                    print("EROARE: Imaginea nu a fost salvata!")
                    break

                frame_number += 1

                if result == "PASS":
                    passed += 1

                timestamp = datetime.now().isoformat(
                    timespec="milliseconds"
                )

                writer.writerow([
                    current,
                    len(expected_ids),
                    len(detected_ids),
                    expected_ids,
                    detected_ids,
                    result,
                    timestamp,
                    str(image_path.relative_to(BASE_DIR))
                ])

                file.flush()

                print(
                    f"Cadru {current}/{TOTAL_FRAMES} | "
                    f"Asteptat: {expected_ids} | "
                    f"Detectat: {detected_ids} | {result}"
                )

            elif key == ord("q"):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()

# Rezultate finale
print("\n========== REZULTATE TEST ==========")
print(f"Cadre testate: {frame_number}/{TOTAL_FRAMES}")
print(f"Teste corecte: {passed}")
print(f"Teste incorecte: {frame_number - passed}")

if frame_number > 0:
    accuracy = passed / frame_number * 100
    print(f"Rata de succes: {accuracy:.2f}%")

if frame_number < TOTAL_FRAMES:
    print("ATENTIE: Testul este incomplet!")

print(f"Raport CSV: {csv_path}")
print(f"Imagini salvate: {frames_dir}")
print("====================================")
