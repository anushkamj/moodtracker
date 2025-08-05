import cv2
from fer import FER

cap = cv2.VideoCapture(0)
detector = FER(mtcnn=True)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip the frame horizontally (mirror effect)
    flipped_frame = cv2.flip(frame, 1)

    result = detector.detect_emotions(flipped_frame)

    if result:
        emotions = result[0]["emotions"]
        top_emotion = max(emotions, key=emotions.get)
        print(f"Emotion detected: {top_emotion}")

        # Put text on the flipped frame (so text stays readable)
        cv2.putText(flipped_frame, top_emotion, (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Face Mood Tracker", flipped_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
