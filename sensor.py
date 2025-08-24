import cv2
import mediapipe as mp
import numpy as np

# === Inisialisasi MediaPipe ===
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# === Inisialisasi Kamera dan Deteksi Wajah ===
cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

canvas = None
prev_points = {}
draw_color = (0, 0, 255)  # Merah

# === Fungsi untuk Deteksi Jari Terangkat ===
def jari_terangkat(lm_list, jari_idx):
    return lm_list[jari_idx].y < lm_list[jari_idx - 2].y

# === Loop Utama ===
while cap.isOpened():
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    if not ret:
        break

    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    if canvas is None:
        canvas = np.zeros_like(frame)

    if results.multi_hand_landmarks:
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            lm = hand_landmarks.landmark
            h, w, _ = frame.shape
            x = int(lm[8].x * w)
            y = int(lm[8].y * h)

            # Deteksi jari
            telunjuk_up = jari_terangkat(lm, 8)
            jempol_up = jari_terangkat(lm, 4)
            tengah_up = jari_terangkat(lm, 12)
            manis_up = jari_terangkat(lm, 16)
            kelingking_up = jari_terangkat(lm, 20)

            hand_id = f"hand_{idx}"
            prev_x, prev_y = prev_points.get(hand_id, (None, None))

            # Gambar hanya jika telunjuk saja yang terangkat
            if telunjuk_up and not any([jempol_up, tengah_up, manis_up, kelingking_up]):
                if prev_x is not None and prev_y is not None:
                    cv2.line(canvas, (prev_x, prev_y), (x, y), draw_color, 5)
                prev_points[hand_id] = (x, y)
                cv2.putText(frame, "✍️ Menggambar (Telunjuk Aktif)", (10, 70 + idx * 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, draw_color, 2)
            else:
                prev_points[hand_id] = (None, None)

            # Gambar landmark tangan
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )
    else:
        prev_points = {}

    # === Deteksi Wajah ===
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    for (fx, fy, fw, fh) in faces:
        cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (255, 255, 0), 2)
        cv2.putText(frame, "Wajah", (fx, fy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    # Gabungkan canvas dan frame
    frame = cv2.add(frame, canvas)

    # Tampilkan instruksi
    cv2.putText(frame, "Tekan 'c' untuk hapus, 'q' untuk keluar", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 2)

    cv2.imshow("Webcam Drawing + Face Detection", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas = np.zeros_like(frame)

cap.release()
cv2.destroyAllWindows()

