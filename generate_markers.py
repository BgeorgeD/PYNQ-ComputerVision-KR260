
import cv2 as cv
import os

# Directorul pentru imaginile generate
os.makedirs("markers", exist_ok=True)

# Acelasi dictionar utilizat de profesor
aruco_dict = cv.aruco.getPredefinedDictionary(
    cv.aruco.DICT_6X6_250
)

# ID-urile markerelor
marker_ids = [23, 45, 100]

for marker_id in marker_ids:

    # Generarea markerului
    marker_image = cv.aruco.generateImageMarker(
        aruco_dict, marker_id, 400
    )

    # Adaugarea marginii albe
    marker_image = cv.copyMakeBorder(
        marker_image,
        50, 50, 50, 50,
        cv.BORDER_CONSTANT,
        value=255
    )

    # Salvarea imaginii
    filename = f"markers/marker_{marker_id}.png"

    if cv.imwrite(filename, marker_image):
        print(f"Marker ID {marker_id} salvat: {filename}")
    else:
        print(f"Eroare la salvare: {filename}")

print("Generarea markerelor s-a terminat.")
