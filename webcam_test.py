import cv2

# 0 is usually the default built-in webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # This is where you would eventually call your model:
    # results = my_model.predict(frame)

    cv2.imshow('Desktop Prototyping', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()