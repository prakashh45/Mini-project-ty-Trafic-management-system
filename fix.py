import cv2

cap = cv2.VideoCapture('output/intersection_output.mp4')
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter('output/fixed.avi', cv2.VideoWriter_fourcc(*'XVID'), fps, (w,h))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    out.write(frame)

cap.release()
out.release()
print("Done!")