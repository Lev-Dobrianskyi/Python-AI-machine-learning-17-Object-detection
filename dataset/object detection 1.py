import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
video = cv2.VideoCapture("video/people.mp4")
cv2.namedWindow("Object tracking", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Object tracking", 960, 540)
while video.isOpened():
    frameSuccess, frame   = video.read()
    if not frameSuccess:
        break

    result = model.track(
        frame,
        persist=True,
        conf=0.01,
        tracker="bytetrack.yaml",
        verbose=True
    )[0]

    image = result.plot()

    cv2.imshow("Object tracking", image)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()

"""result = model.predict(
    source="Test image.png",
    show = True,
    conf = 0.01
)

image = result[0].plot()
cv2.imshow("YOLO ", image)

cv2.waitKey(0)
cv2.destroyAllWindows()"""