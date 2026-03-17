import cv2
import numpy as np
from ultralytics import YOLO

# 1. Load the YOLOv8 model
model = YOLO('yolov8n.pt')

# 2. Open the video file
video_path = 'data/traffic_video.mp4'
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Error: Could not find '{video_path}'.")
    exit()

# ---------------------------------------------------------
# 3. DEFINE THE LANES FOR YOUR SPECIFIC VIDEO
# ---------------------------------------------------------
# Coordinates customized for the provided 3-lane intersection video
# Mapped to a 1020x600 resolution frame

# Left Lane (Silver car lane) - Blue
lane1_points = np.array([
    [0, 600],    # Bottom-left
    [220, 50],   # Top-left
    [320, 50],   # Top-right
    [360, 600]   # Bottom-right
], np.int32)

# Middle Lane (Dark cars lane) - Yellow
lane2_points = np.array([
    [360, 600],  # Bottom-left
    [320, 50],   # Top-left
    [410, 50],   # Top-right
    [480, 600]   # Bottom-right
], np.int32)

# Right Turn/Exit Lane - Green
lane3_points = np.array([
    [540, 600],  # Bottom-left
    [430, 150],  # Top-left (starts further down the road)
    [580, 150],  # Top-right
    [950, 600]   # Bottom-right
], np.int32)

print("Starting lane-based video stream. Press 'q' to quit.")

# 4. Process the video
while True:
    success, frame = cap.read()
    if not success:
        break

    # Resize frame to match our coordinate mapping
    frame = cv2.resize(frame, (1020, 600))

    # Run YOLOv8 detection
    results = model.predict(frame, classes=[2, 3, 5, 7], conf=0.4, verbose=False)

    # Let Ultralytics draw the standard bounding boxes first
    annotated_frame = results[0].plot()

    # Draw our 3 Lane Polygons over the frame
    cv2.polylines(annotated_frame, [lane1_points], isClosed=True, color=(255, 0, 0), thickness=3)   # Blue
    cv2.polylines(annotated_frame, [lane2_points], isClosed=True, color=(0, 255, 255), thickness=3) # Yellow
    cv2.polylines(annotated_frame, [lane3_points], isClosed=True, color=(0, 255, 0), thickness=3)   # Green

    # Reset counters for this specific frame
    lane1_count = 0
    lane2_count = 0
    lane3_count = 0

    # 5. CHECK WHICH LANE EACH CAR IS IN
    boxes = results[0].boxes
    for box in boxes:
        # Get the coordinates of the bounding box
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        
        # Calculate the bottom-center point of the car
        cx = int((x1 + x2) / 2)
        cy = y2 
        
        # Check Lane 1 (Blue)
        if cv2.pointPolygonTest(lane1_points, (cx, cy), False) >= 0:
            lane1_count += 1
            cv2.circle(annotated_frame, (cx, cy), 8, (255, 0, 0), -1) 
            
        # Check Lane 2 (Yellow)
        elif cv2.pointPolygonTest(lane2_points, (cx, cy), False) >= 0:
            lane2_count += 1
            cv2.circle(annotated_frame, (cx, cy), 8, (0, 255, 255), -1) 

        # Check Lane 3 (Green)
        elif cv2.pointPolygonTest(lane3_points, (cx, cy), False) >= 0:
            lane3_count += 1
            cv2.circle(annotated_frame, (cx, cy), 8, (0, 255, 0), -1) 

    # 6. Display the lane counts on the screen
    cv2.putText(annotated_frame, f'Left Lane (Blue): {lane1_count}', (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    cv2.putText(annotated_frame, f'Middle Lane (Yellow): {lane2_count}', (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(annotated_frame, f'Right Lane (Green): {lane3_count}', (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Show the video
    cv2.imshow("Lane-Based Traffic Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()