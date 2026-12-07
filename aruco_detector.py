
import cv2 as cv

# 1. Alegem tipul markerelor pe care vrem sa le recunoastem
aruco_dict = cv.aruco.getPredefinedDictionary(
    cv.aruco.DICT_6X6_250
)

# 2. Pregatim detectorul de markere
detector = cv.aruco.ArucoDetector(
    aruco_dict,
    cv.aruco.DetectorParameters()
)

# 3. Pornim camera
camera = cv.VideoCapture(0, cv.CAP_V4L2)

if not camera.isOpened():
    camera.release()
    raise SystemExit("Camera nu poate fi deschisa!")

print("Detector ArUco pornit!")
print("Apasati Q pentru oprire.")

try:
    while True:

        # 4. Capturam o imagine de la camera
        ret, frame = camera.read()

        if not ret:
            print("Eroare la citirea camerei!")
            break

        # 5. Transformam imaginea in tonuri de gri
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        # 6. Cautam markere in imagine
        corners, ids, rejected = detector.detectMarkers(gray)

        # 7. Daca am gasit markere, le desenam
        if ids is not None:
            cv.aruco.drawDetectedMarkers(frame, corners, ids)

        # 8. Afisam imaginea pe monitor
        cv.imshow("KR260 - ArUco Detection", frame)

        # 9. Oprim programul daca apasam Q
        if cv.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv.destroyAllWindows()
