import cv2
import numpy as np
import time
import os
import urllib.request

# YOLO configuration and lazy loader variables
yolo_net = None
yolo_classes = []
yolo_output_layers = []
yolo_loaded = False

def load_yolo():
    global yolo_net, yolo_classes, yolo_output_layers, yolo_loaded
    if yolo_loaded:
        return
        
    urls = {
        "yolov4-tiny.weights": "https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights",
        "yolov4-tiny.cfg": "https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg",
        "coco.names": "https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names"
    }
    
    print("\n[YOLO Setup] Checking model files in workspace...")
    for filename, url in urls.items():
        if not os.path.exists(filename):
            print(f"[YOLO Setup] Downloading {filename} (this may take a few seconds)...")
            urllib.request.urlretrieve(url, filename)
            print(f"[YOLO Setup] {filename} downloaded successfully!")
            
    # Load class names
    with open("coco.names", "r") as f:
        yolo_classes = [line.strip() for line in f.readlines()]
        
    print("[YOLO Setup] Loading network into OpenCV DNN module...")
    try:
        yolo_net = cv2.dnn.readNet("yolov4-tiny.weights", "yolov4-tiny.cfg")
    except Exception as e:
        try:
            yolo_net = cv2.dnn.readNetFromDarknet("yolov4-tiny.cfg", "yolov4-tiny.weights")
        except Exception:
            raise RuntimeError(f"Darknet importer is not supported in OpenCV {cv2.__version__}. Please install OpenCV < 5.0.0 (`pip install \"opencv-python<5.0.0\"`). Details: {e}")

    yolo_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    yolo_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    
    # Get output layer names
    layer_names = yolo_net.getLayerNames()
    try:
        yolo_output_layers = [layer_names[i - 1] for i in yolo_net.getUnconnectedOutLayers()]
    except Exception:
        yolo_output_layers = [layer_names[i[0] - 1] for i in yolo_net.getUnconnectedOutLayers()]
        
    yolo_loaded = True
    print("[YOLO Setup] Object detection model loaded successfully!\n")

def nothing(x):
    pass

# Initialize video capture (try DirectShow backend first as it is more stable on Windows)
print("Initializing webcam capture...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Warning: DirectShow failed on camera index 0. Trying default backend on index 0...")
    cap = cv2.VideoCapture(0)
    
if not cap.isOpened():
    print("Warning: Camera index 0 failed. Trying DirectShow on camera index 1...")
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    
if not cap.isOpened():
    print("Warning: DirectShow failed on index 1. Trying default backend on index 1...")
    cap = cv2.VideoCapture(1)

if not cap.isOpened():
    raise IOError("Error: Could not open webcam on index 0 or 1. Please ensure your webcam is plugged in and close any other applications using it (such as Teams, Zoom, or Browser webcam tools).")

# Set frame dimensions
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
if frame_width == 0 or frame_height == 0:
    # Fallback to standard resolution if dimensions are not reported
    frame_width, frame_height = 640, 480

# Create separate canvas for persistent drawing (same size as webcam frame)
canvas = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)

# Create window for calibration trackbars
cv2.namedWindow("HSV Color Calibration", cv2.WINDOW_NORMAL)
cv2.resizeWindow("HSV Color Calibration", 400, 350)

# Trackbars for HSV range (Default settings optimized for typical blue object)
cv2.createTrackbar("Lower H", "HSV Color Calibration", 90, 179, nothing)
cv2.createTrackbar("Lower S", "HSV Color Calibration", 50, 255, nothing)
cv2.createTrackbar("Lower V", "HSV Color Calibration", 50, 255, nothing)
cv2.createTrackbar("Upper H", "HSV Color Calibration", 130, 179, nothing)
cv2.createTrackbar("Upper S", "HSV Color Calibration", 255, 255, nothing)
cv2.createTrackbar("Upper V", "HSV Color Calibration", 255, 255, nothing)

# Define drawing colors (BGR format) and their corresponding labels
colors = [
    (255, 255, 255),  # CLEAR button (White)
    (255, 0, 0),      # Blue
    (0, 255, 0),      # Green
    (0, 0, 255),      # Red
    (0, 255, 255),    # Yellow
    (128, 128, 128)   # Eraser (Grey)
]
color_names = ["CLEAR", "BLUE", "GREEN", "RED", "YELLOW", "ERASER"]

# Button positions at the top of the frame
# We will space them horizontally across the frame width
num_buttons = len(colors)
button_width = frame_width // num_buttons
button_height = 60

# State variables
active_color_idx = 1  # Default active color is Blue
brush_size = 5
prev_x, prev_y = None, None
mode = 0  # 0: Color-based Air Canvas, 1: Motion Trail, 2: Object Detection & Counting

# Motion detection variables
prev_frame = None
motion_trail = []
max_trail_len = 35

# Frame rate calculation variables
fps_start_time = time.time()
fps_frame_count = 0
fps_display = 0.0

print("\n--- Moving-Object-Detection & Live Webcam Drawing App Launched ---")
print("Controls:")
print("  'm' - Toggle between modes (Air Canvas / Motion Trail / Object Detection)")
print("  'c' - Clear canvas")
print("  'u' - Increase brush size (+1)")
print("  'd' - Decrease brush size (-1)")
print("  'q' or ESC - Exit application\n")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab webcam frame. Exiting...")
        break

    # Mirror the frame horizontally to make drawing/moving intuitive
    frame = cv2.flip(frame, 1)
    
    # Calculate FPS
    fps_frame_count += 1
    elapsed_time = time.time() - fps_start_time
    if elapsed_time >= 1.0:
        fps_display = fps_frame_count / elapsed_time
        fps_frame_count = 0
        fps_start_time = time.time()

    # Get HSV values from calibration trackbars
    l_h = cv2.getTrackbarPos("Lower H", "HSV Color Calibration")
    l_s = cv2.getTrackbarPos("Lower S", "HSV Color Calibration")
    l_v = cv2.getTrackbarPos("Lower V", "HSV Color Calibration")
    u_h = cv2.getTrackbarPos("Upper H", "HSV Color Calibration")
    u_s = cv2.getTrackbarPos("Upper S", "HSV Color Calibration")
    u_v = cv2.getTrackbarPos("Upper V", "HSV Color Calibration")
    
    lower_bound = np.array([l_h, l_s, l_v])
    upper_bound = np.array([u_h, u_s, u_v])

    # ----------------------------------------------------
    # MODE 0: COLOR-BASED AIR CANVAS DRAWING
    # ----------------------------------------------------
    if mode == 0:
        # Convert to HSV space
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Threshold the image to isolate the calibrated color
        mask = cv2.inRange(hsv, lower_bound, upper_bound)
        
        # Apply morphological operations to remove noise
        mask = cv2.erode(mask, None, iterations=1)
        mask = cv2.dilate(mask, None, iterations=2)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Show mask in calibration window
        cv2.imshow("HSV Color Calibration", mask)
        
        centroid = None
        if contours:
            # Find the largest contour by area
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Only track if contour is large enough to filter out noise
            if cv2.contourArea(largest_contour) > 600:
                # Get the centroid coordinates
                M = cv2.moments(largest_contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    centroid = (cx, cy)
                    
                    # Highlight the tracked object with a bounding circle
                    ((x, y), radius) = cv2.minEnclosingCircle(largest_contour)
                    cv2.circle(frame, (int(x), int(y)), int(radius), (255, 255, 0), 2)
                    cv2.circle(frame, centroid, 6, (0, 0, 255), -1)

        # Drawing and button-interaction logic
        if centroid is not None:
            cx, cy = centroid
            
            # Check if pointer is in the top panel (button area)
            if cy < button_height:
                clicked_idx = cx // button_width
                if clicked_idx < num_buttons:
                    if clicked_idx == 0:
                        # Clear button selected
                        canvas.fill(0)
                        print("Canvas cleared.")
                        # Brief sleep to avoid rapid clearing loop
                        time.sleep(0.2)
                    else:
                        # Color or Eraser selected
                        active_color_idx = clicked_idx
                        print(f"Selected: {color_names[clicked_idx]}")
                prev_x, prev_y = None, None  # Reset drawing coordinates inside button panel
            else:
                # If pointer is in the drawing area
                if prev_x is not None and prev_y is not None:
                    # Filter out sudden large jumps to avoid jagged connecting lines (e.g. tracking glitch)
                    distance = np.sqrt((cx - prev_x)**2 + (cy - prev_y)**2)
                    if distance < 80:
                        if color_names[active_color_idx] == "ERASER":
                            # Erasing draws black pixels on the canvas mask
                            cv2.line(canvas, (prev_x, prev_y), (cx, cy), (0, 0, 0), brush_size * 4)
                        else:
                            # Draw line on the persistent canvas
                            cv2.line(canvas, (prev_x, prev_y), (cx, cy), colors[active_color_idx], brush_size)
                
                prev_x, prev_y = cx, cy
        else:
            # Reset previous coordinates if tracking is lost to prevent joining line segments
            prev_x, prev_y = None, None

    # ----------------------------------------------------
    # MODE 1: MOTION-BASED TRAIL DETECTION
    # ----------------------------------------------------
    elif mode == 1:
        # Convert to grayscale and apply Gaussian blur to reduce noise
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        
        # Check if we have a previous frame to compare
        if prev_frame is None:
            prev_frame = gray
            cv2.imshow("HSV Color Calibration", np.zeros((300, 400), dtype=np.uint8))
        else:
            # Absolute difference between current and previous frame
            frame_diff = cv2.absdiff(prev_frame, gray)
            
            # Threshold to get motion binary mask
            _, thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)
            
            # Dilate the thresholded image to fill in holes
            thresh = cv2.dilate(thresh, None, iterations=2)
            
            # Find contours of moving objects
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            motion_detected = False
            largest_motion_area = 0
            largest_motion_centroid = None
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 1000:  # Minimum motion threshold
                    motion_detected = True
                    # Draw green bounding box around moving objects
                    (x, y, w, h) = cv2.boundingRect(contour)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    
                    # Track the largest moving object centroid
                    if area > largest_motion_area:
                        largest_motion_area = area
                        M = cv2.moments(contour)
                        if M["m00"] != 0:
                            mcx = int(M["m10"] / M["m00"])
                            mcy = int(M["m01"] / M["m00"])
                            largest_motion_centroid = (mcx, mcy)
            
            # Add largest motion centroid to trail history
            if largest_motion_centroid is not None:
                motion_trail.append(largest_motion_centroid)
            else:
                # If no motion, slowly fade or clean the trail by popping the oldest points
                if motion_trail:
                    motion_trail.pop(0)
            
            # Keep trail history bounded
            if len(motion_trail) > max_trail_len:
                motion_trail.pop(0)
                
            # Draw the trailing line path
            for i in range(1, len(motion_trail)):
                if motion_trail[i - 1] is None or motion_trail[i] is None:
                    continue
                # Calculate thickness and transparency fading effect
                thickness = int(np.sqrt(max_trail_len / float(i + 1)) * brush_size)
                # Draw lines directly on the active frame (temporary trail)
                cv2.line(frame, motion_trail[i - 1], motion_trail[i], (0, 165, 255), thickness) # Orange trail
                
            # Update previous frame
            prev_frame = gray
            
            # Show diff mask in calibration window
            cv2.imshow("HSV Color Calibration", thresh)

    # ----------------------------------------------------
    # MODE 2: OBJECT DETECTION & COUNTING
    # ----------------------------------------------------
    elif mode == 2:
        # Lazy load YOLO model files if not yet done
        if not yolo_loaded:
            loading_frame = frame.copy()
            cv2.putText(loading_frame, "Downloading YOLOv4-tiny Model... Please wait.", 
                        (30, frame_height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            cv2.imshow("Live Webcam Drawing & Motion Detection", loading_frame)
            cv2.waitKey(1)
            load_yolo()

        # Perform object detection
        height, width, _ = frame.shape
        # YOLOv4-tiny blob sizing: 416x416 is optimal for precision & frame-rate
        blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416), (0, 0, 0), True, crop=False)
        yolo_net.setInput(blob)
        outs = yolo_net.forward(yolo_output_layers)

        class_ids = []
        confidences = []
        boxes = []

        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                # Filter detections using a confidence threshold (30%)
                if confidence > 0.3:
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)

                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)

                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        # Apply Non-Maximum Suppression to eliminate redundant overlapping boxes
        indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.3, 0.4)

        object_counts = {}
        for i in range(len(boxes)):
            if i in indexes:
                x, y, w, h = boxes[i]
                label = str(yolo_classes[class_ids[i]])
                confidence = confidences[i]

                # Tally detected items
                object_counts[label] = object_counts.get(label, 0) + 1

                # Use a specific high-contrast color for target objects like cell phones
                color = (255, 191, 0) if label == "cell phone" else (0, 255, 0)
                
                # Draw bounding box and class label
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, f"{label} {confidence:.2f}", (x, y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
        # Minimize calibration view during object detection
        cv2.imshow("HSV Color Calibration", np.zeros((150, 300), dtype=np.uint8))

    # ----------------------------------------------------
    # RENDER INTERACTIVE UI OVERLAYS
    # ----------------------------------------------------
    # 1. Merge the persistent Air Canvas onto the webcam frame (only in Mode 0)
    if mode == 0:
        # Convert canvas to grayscale to create a binary mask of drawing
        canvas_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, canvas_mask = cv2.threshold(canvas_gray, 1, 255, cv2.THRESH_BINARY)
        
        # Invert mask
        canvas_mask_inv = cv2.bitwise_not(canvas_mask)
        
        # Black out the area of drawing in the webcam frame
        frame_bg = cv2.bitwise_and(frame, frame, mask=canvas_mask_inv)
        
        # Take only content from canvas
        canvas_fg = cv2.bitwise_and(canvas, canvas, mask=canvas_mask)
        
        # Add the two images together
        frame = cv2.add(frame_bg, canvas_fg)

    # 2. Draw Header Panel Buttons (in Mode 0)
    if mode == 0:
        for idx, col in enumerate(colors):
            x_start = idx * button_width
            x_end = (idx + 1) * button_width
            
            # Draw button background
            cv2.rectangle(frame, (x_start, 0), (x_end, button_height), col, -1)
            # Outline
            cv2.rectangle(frame, (x_start, 0), (x_end, button_height), (50, 50, 50), 1)
            
            # Button Text Color: Dark text for light backgrounds (CLEAR, YELLOW), White for others
            text_color = (0, 0, 0) if idx in [0, 4] else (255, 255, 255)
            # Special case for Eraser (which has grey color, black text looks cleaner)
            if idx == 5:
                text_color = (0, 0, 0)
                
            # Draw text label in button
            font = cv2.FONT_HERSHEY_SIMPLEX
            text_size = cv2.getTextSize(color_names[idx], font, 0.5, 2)[0]
            text_x = x_start + (button_width - text_size[0]) // 2
            text_y = (button_height + text_size[1]) // 2
            cv2.putText(frame, color_names[idx], (text_x, text_y), font, 0.5, text_color, 2)
            
            # Highlight current active selection with thick border
            if idx == active_color_idx:
                cv2.rectangle(frame, (x_start + 4, 4), (x_end - 4, button_height - 4), (0, 0, 0), 3)
                cv2.rectangle(frame, (x_start + 6, 6), (x_end - 6, button_height - 6), (255, 255, 255), 2)
    
    # 3. Draw Status Overlays & Instructions
    overlay_y = button_height + 25 if mode == 0 else 30
    
    if mode == 0:
        mode_text = "MODE: Air Canvas (Color Tracking)"
        mode_color = (255, 0, 0)
    elif mode == 1:
        mode_text = "MODE: Motion Trail Detection"
        mode_color = (0, 165, 255)
    else:
        mode_text = "MODE: Object Detection & Counting"
        mode_color = (0, 255, 0)
        
    # Draw status background panel
    cv2.rectangle(frame, (5, overlay_y - 20), (450, overlay_y + 45), (0, 0, 0), -1)
    
    # Text displays
    cv2.putText(frame, mode_text, (10, overlay_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, mode_color, 1, cv2.LINE_AA)
    
    if mode == 0:
        active_color_name = color_names[active_color_idx]
        cv2.putText(frame, f"Color: {active_color_name} | Brush: {brush_size}px", 
                    (10, overlay_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    elif mode == 1:
        cv2.putText(frame, f"Motion Trail Points: {len(motion_trail)} | Brush: {brush_size}px", 
                    (10, overlay_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    else:
        # Display list of counted items
        if object_counts:
            count_str = ", ".join([f"{k}: {v}" for k, v in object_counts.items()])
            cv2.putText(frame, f"Counts -> {count_str}", 
                        (10, overlay_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(frame, "Counts -> None detected", 
                        (10, overlay_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
        
    cv2.putText(frame, f"FPS: {fps_display:.1f}", 
                (10, overlay_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    # Instructions box (bottom left)
    cv2.rectangle(frame, (5, frame_height - 65), (450, frame_height - 5), (0, 0, 0), -1)
    cv2.putText(frame, "Controls: 'm': Toggle Mode (3 Modes) | 'c': Clear | 'q': Exit", 
                (10, frame_height - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, "          'u': Brush Up (+1) | 'd': Brush Down (-1)", 
                (10, frame_height - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # Display final composite frame
    cv2.imshow("Live Webcam Drawing & Motion Detection", frame)

    # Key event listener
    key = cv2.waitKey(1) & 0xFF
    
    # 'q' or Esc to exit
    if key == ord('q') or key == 27:
        break
        
    # 'm' to toggle modes
    elif key == ord('m'):
        mode = (mode + 1) % 3
        prev_x, prev_y = None, None
        prev_frame = None
        motion_trail.clear()
        mode_names = ["Air Canvas", "Motion Trail", "Object Detection & Counting"]
        print(f"Switched mode to: {mode_names[mode]}")
        
    # 'c' to clear canvas
    elif key == ord('c'):
        canvas.fill(0)
        motion_trail.clear()
        print("Canvas & Trails cleared.")
        
    # 'u' to increase brush size
    elif key == ord('u'):
        brush_size = min(30, brush_size + 1)
        print(f"Brush size: {brush_size}")
        
    # 'd' to decrease brush size
    elif key == ord('d'):
        brush_size = max(1, brush_size - 1)
        print(f"Brush size: {brush_size}")

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("Webcam feed released. Goodbye!")
