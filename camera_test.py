
import cv2

# Deschidem camera USB
camera = cv2.VideoCapture(0, cv2.CAP_V4L2)

if not camera.isOpened():
    print("EROARE: Camera nu poate fi deschisa!")
    camera.release()
    exit(1)

print("Camera conectata cu succes!")
print("Apasati Q pentru a opri programul.")

try:
    while True:
        ret, frame = camera.read()

        if not ret:
            print("EROARE: Nu putem captura imaginea!")
            break

        cv2.imshow("KR260 - Camera Test", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()

print("Camera a fost inchisa.")
