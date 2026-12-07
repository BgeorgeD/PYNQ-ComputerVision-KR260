
import csv
import os
import time
from datetime import datetime

CSV_FILE = "results/detections_filtered.csv"

# Intervalul minim dintre doua raportari
REPORT_INTERVAL = 5

# Memoria ultimelor raportari pentru fiecare marker
last_reported = {}

# Initializarea fisierului CSV
def initialize_csv():

    os.makedirs("results", exist_ok=True)

    if not os.path.exists(CSV_FILE) or os.path.getsize(CSV_FILE) == 0:

        with open(CSV_FILE, "w", newline="", encoding="utf-8") as file:

            writer = csv.writer(file)

            writer.writerow([
                "ID",
                "Center_X",
                "Center_Y",
                "Timestamp"
            ])

# Salvarea unei detectii
def log_detection(marker_id, center_x, center_y):

    marker_id = int(marker_id)

    # Timpul curent pentru verificarea intervalului
    current_time = time.monotonic()

    # Verificam daca markerul a mai fost salvat
    if marker_id in last_reported:

        elapsed_time = current_time - last_reported[marker_id]

        # Daca nu au trecut 5 secunde, nu salvam
        if elapsed_time < REPORT_INTERVAL:
            return False

    # Generam data si ora detectiei
    timestamp = datetime.now().isoformat(
        sep=" ", timespec="milliseconds"
    )

    # Salvam informatiile in CSV
    with open(CSV_FILE, "a", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            marker_id,
            center_x,
            center_y,
            timestamp
        ])

    # Memorăm momentul ultimei raportari
    last_reported[marker_id] = current_time

    print(f"Marker {marker_id} salvat in CSV!")

    return True
