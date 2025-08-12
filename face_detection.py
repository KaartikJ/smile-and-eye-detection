import cv2
face_detection = cv2.CascadeClassifier('haarcascade_frontalface_alt2.xml')
eye_detection = cv2.CascadeClassifier('haarcascade_eye.xml')
smile_detection = cv2.CascadeClassifier('haarcascade_smile.xml')
cap= cv2.VideoCapture(0)
while True:
    ret, frame= cap.read()
    grey= cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces= face_detection.detectMultiScale(grey, 1.1, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        roi_grey = grey[y:y + h, x:x + w]
        roi_color = frame[y:y + h, x:x + w]
        eyes = eye_detection.detectMultiScale(roi_grey, 1.1, 10)
        if len(eyes) > 0:
            cv2.putText(frame, "Eyes Detected", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (255, 0, 0), 2)
        smile = smile_detection.detectMultiScale(roi_grey, 1.8, 20)
        if len(smile) > 0:
            cv2.putText(frame, "Smile Detected", (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        for (sx, sy, sw, sh) in smile:
            cv2.rectangle(roi_color, (sx, sy), (sx + sw, sy + sh), (0, 0, 255), 2)
    cv2.imshow("Face Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
