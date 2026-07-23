import cv2
import numpy as np
import streamlit as st
import time
import os
import urllib.request

# Try importing streamlit_webrtc for Cloud Browser webcam streaming
try:
    from streamlit_webrtc import streamlit_webrtc_streamer, VideoProcessorBase, RTCConfiguration, WebRtcMode
    import av
    HAS_WEBRTC = True
except ImportError:
    HAS_WEBRTC = False

# Global YOLO configuration variables
yolo_net = None
yolo_classes = []
yolo_output_layers = []
yolo_loaded = False

def download_and_load_yolo():
    global yolo_net, yolo_classes, yolo_output_layers, yolo_loaded
    if yolo_loaded:
        return
    urls = {
        "yolov4-tiny.weights": "https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights",
        "yolov4-tiny.cfg": "https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg",
        "coco.names": "https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names"
    }
    
    for filename, url in urls.items():
        if not os.path.exists(filename):
            urllib.request.urlretrieve(url, filename)
            
    with open("coco.names", "r") as f:
        yolo_classes = [line.strip() for line in f.readlines()]
        
    try:
        yolo_net = cv2.dnn.readNet("yolov4-tiny.weights", "yolov4-tiny.cfg")
    except Exception as e:
        try:
            yolo_net = cv2.dnn.readNetFromDarknet("yolov4-tiny.cfg", "yolov4-tiny.weights")
        except Exception:
            raise RuntimeError(f"Darknet importer is not supported in OpenCV {cv2.__version__}. Please install OpenCV < 5.0.0 (`pip install opencv-python<5.0.0`). Details: {e}")

    yolo_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    yolo_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    
    layer_names = yolo_net.getLayerNames()
    try:
        yolo_output_layers = [layer_names[i - 1] for i in yolo_net.getUnconnectedOutLayers()]
    except Exception:
        yolo_output_layers = [layer_names[i[0] - 1] for i in yolo_net.getUnconnectedOutLayers()]
    yolo_loaded = True

# Page configuration
st.set_page_config(
    page_title="Live Virtual Canvas & Motion Detector",
    page_icon="🎨",
    layout="wide"
)

st.title("🎨 Live Webcam Drawing & Motion Detection")
st.markdown("Run real-time computer vision drawing and motion tracking directly in your browser or desktop environment!")

# Initialize session state variables
if 'canvas' not in st.session_state:
    st.session_state.canvas = None
if 'motion_trail' not in st.session_state:
    st.session_state.motion_trail = []
if 'prev_x' not in st.session_state:
    st.session_state.prev_x = None
if 'prev_y' not in st.session_state:
    st.session_state.prev_y = None

# Sidebar Controls
st.sidebar.title("🎮 Controls & Settings")

# Connection mode selector (Local Hardware Video Capture vs Cloud Browser WebRTC)
stream_type = st.sidebar.radio(
    "🌐 Select Connection Mode",
    ["Local Webcam (Direct Desktop Capture)", "Cloud WebRTC Stream (Browser Camera)"],
    index=0
)

mode = st.sidebar.selectbox("Select Computer Vision Mode", [
    "Air Canvas (Color Tracking)", 
    "Motion Trail Detection",
    "Object Detection & Counting"
])

colors = {
    "BLUE": (255, 0, 0),      # BGR
    "GREEN": (0, 255, 0),
    "RED": (0, 0, 255),
    "YELLOW": (0, 255, 255),
    "ERASER": (0, 0, 0)
}
active_color_name = st.sidebar.selectbox("Drawing Color", list(colors.keys()), index=0)
active_color = colors[active_color_name]

brush_size = st.sidebar.slider("Brush Size (px)", min_value=1, max_value=30, value=5, key="brush_size_slider")

# Clear Canvas button
if st.sidebar.button("🗑️ Clear Canvas / Trails"):
    st.session_state.canvas = None
    st.session_state.motion_trail = []
    st.session_state.prev_x = None
    st.session_state.prev_y = None
    st.sidebar.success("Canvas cleared!")

# HSV Calibration Expander
with st.sidebar.expander("🛠️ Color Tracking Calibration (HSV Range)", expanded=False):
    st.markdown("Adjust these sliders to isolate your tracking object (white) from background (black).")
    lower_h = st.slider("Lower Hue", 0, 179, 90, key="lh")
    lower_s = st.slider("Lower Sat", 0, 255, 50, key="ls")
    lower_v = st.slider("Lower Val", 0, 255, 50, key="lv")
    upper_h = st.slider("Upper Hue", 0, 179, 130, key="uh")
    upper_s = st.slider("Upper Sat", 0, 255, 255, key="us")
    upper_v = st.slider("Upper Val", 0, 255, 255, key="uv")

lower_bound = np.array([lower_h, lower_s, lower_v])
upper_bound = np.array([upper_h, upper_s, upper_v])

st.sidebar.markdown("---")
st.sidebar.subheader("📊 Counted Objects")
counts_placeholder = st.sidebar.empty()

# Layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("Webcam View")
    frame_placeholder = st.empty()

with col2:
    st.subheader("HSV Mask / Motion Mask")
    mask_placeholder = st.empty()

# ----------------------------------------------------
# CLOUD WEBRTC MODE (FOR DEPLOYMENT ON STREAMLIT CLOUD / HF)
# ----------------------------------------------------
if stream_type == "Cloud WebRTC Stream (Browser Camera)":
    if not HAS_WEBRTC:
        st.error("`streamlit-webrtc` library is not installed. Run `pip install streamlit-webrtc av` to enable Cloud WebRTC mode.")
    else:
        st.info("⚡ WebRTC Streamer initialized! Click **START** below to grant browser webcam access.")
        
        class VideoProcessor(VideoProcessorBase):
            def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
                img = frame.to_ndarray(format="bgr24")
                img = cv2.flip(img, 1)
                cv2.putText(img, f"Mode: {mode}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                return av.VideoFrame.from_ndarray(img, format="bgr24")

        webrtc_streamer(
            key="cloud-webcam",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}),
            video_processor_factory=VideoProcessor,
            media_stream_constraints={"video": True, "audio": False},
        )

# ----------------------------------------------------
# LOCAL WEBCAM MODE (DIRECT OPENCV CAPTURE)
# ----------------------------------------------------
else:
    run_camera = st.sidebar.checkbox("📷 Start Local Webcam Feed", value=False)
    
    if run_camera:
        # Cross-platform webcam initialization
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(1)

        if not cap.isOpened():
            st.error("Error: Could not access local webcam. Ensure no other application (Zoom, Teams, Browser) is using it.")
        else:
            frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if frame_width == 0 or frame_height == 0:
                frame_width, frame_height = 640, 480

            if st.session_state.canvas is None or st.session_state.canvas.shape[:2] != (frame_height, frame_width):
                st.session_state.canvas = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)

            prev_frame = None
            max_trail_len = 35

            while run_camera:
                ret, frame = cap.read()
                if not ret:
                    st.error("Failed to read frame from webcam.")
                    break

                frame = cv2.flip(frame, 1)
                
                # Dynamically retrieve updated slider bounds from session state
                curr_l_h = st.session_state.get('lh', lower_h)
                curr_l_s = st.session_state.get('ls', lower_s)
                curr_l_v = st.session_state.get('lv', lower_v)
                curr_u_h = st.session_state.get('uh', upper_h)
                curr_u_s = st.session_state.get('us', upper_s)
                curr_u_v = st.session_state.get('uv', upper_v)
                curr_lower_bound = np.array([curr_l_h, curr_l_s, curr_l_v])
                curr_upper_bound = np.array([curr_u_h, curr_u_s, curr_u_v])
                curr_brush_size = st.session_state.get('brush_size_slider', brush_size)

                # Air Canvas Mode
                if mode == "Air Canvas (Color Tracking)":
                    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                    mask = cv2.inRange(hsv, curr_lower_bound, curr_upper_bound)
                    mask = cv2.erode(mask, None, iterations=1)
                    mask = cv2.dilate(mask, None, iterations=2)

                    mask_placeholder.image(mask, channels="GRAY")

                    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    centroid = None

                    if contours:
                        largest_contour = max(contours, key=cv2.contourArea)
                        if cv2.contourArea(largest_contour) > 500:
                            M = cv2.moments(largest_contour)
                            if M["m00"] != 0:
                                cx = int(M["m10"] / M["m00"])
                                cy = int(M["m01"] / M["m00"])
                                centroid = (cx, cy)

                                ((x, y), radius) = cv2.minEnclosingCircle(largest_contour)
                                cv2.circle(frame, (int(x), int(y)), int(radius), (255, 255, 0), 2)
                                cv2.circle(frame, centroid, 6, (0, 0, 255), -1)

                    if centroid is not None:
                        cx, cy = centroid
                        px, py = st.session_state.prev_x, st.session_state.prev_y

                        if px is not None and py is not None:
                            dist = np.sqrt((cx - px)**2 + (cy - py)**2)
                            if dist < 80:
                                if active_color_name == "ERASER":
                                    cv2.line(st.session_state.canvas, (px, py), (cx, cy), (0, 0, 0), curr_brush_size * 4)
                                else:
                                    cv2.line(st.session_state.canvas, (px, py), (cx, cy), active_color, curr_brush_size)
                        
                        st.session_state.prev_x = cx
                        st.session_state.prev_y = cy
                    else:
                        st.session_state.prev_x = None
                        st.session_state.prev_y = None

                    canvas_gray = cv2.cvtColor(st.session_state.canvas, cv2.COLOR_BGR2GRAY)
                    _, canvas_mask = cv2.threshold(canvas_gray, 1, 255, cv2.THRESH_BINARY)
                    canvas_mask_inv = cv2.bitwise_not(canvas_mask)
                    
                    frame_bg = cv2.bitwise_and(frame, frame, mask=canvas_mask_inv)
                    canvas_fg = cv2.bitwise_and(st.session_state.canvas, st.session_state.canvas, mask=canvas_mask)
                    frame = cv2.add(frame_bg, canvas_fg)

                # Motion Trail Mode
                elif mode == "Motion Trail Detection":
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    gray = cv2.GaussianBlur(gray, (21, 21), 0)

                    if prev_frame is None:
                        prev_frame = gray
                        mask_placeholder.image(np.zeros((frame_height, frame_width), dtype=np.uint8), channels="GRAY")
                    else:
                        frame_diff = cv2.absdiff(prev_frame, gray)
                        _, thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)
                        thresh = cv2.dilate(thresh, None, iterations=2)

                        mask_placeholder.image(thresh, channels="GRAY")

                        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        largest_motion_centroid = None
                        largest_area = 0

                        for contour in contours:
                            area = cv2.contourArea(contour)
                            if area > 1000:
                                (mx, my, mw, mh) = cv2.boundingRect(contour)
                                cv2.rectangle(frame, (mx, my), (mx + mw, my + mh), (0, 255, 0), 2)

                                if area > largest_area:
                                    largest_area = area
                                    M = cv2.moments(contour)
                                    if M["m00"] != 0:
                                        largest_motion_centroid = (int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"]))

                        if largest_motion_centroid is not None:
                            st.session_state.motion_trail.append(largest_motion_centroid)
                        elif st.session_state.motion_trail:
                            st.session_state.motion_trail.pop(0)

                        if len(st.session_state.motion_trail) > max_trail_len:
                            st.session_state.motion_trail.pop(0)

                        for i in range(1, len(st.session_state.motion_trail)):
                            t_thick = int(np.sqrt(max_trail_len / float(i + 1)) * curr_brush_size)
                            cv2.line(frame, st.session_state.motion_trail[i - 1], st.session_state.motion_trail[i], (0, 165, 255), t_thick)
                        
                        prev_frame = gray

                # Object Detection & Counting Mode
                elif mode == "Object Detection & Counting":
                    if not yolo_loaded:
                        with st.spinner("Downloading and loading YOLOv4-tiny model... Please wait"):
                            download_and_load_yolo()
                    
                    height, width, _ = frame.shape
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

                    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.3, 0.4)

                    object_counts = {}
                    for i in range(len(boxes)):
                        if i in indexes:
                            x, y, w, h = boxes[i]
                            label = str(yolo_classes[class_ids[i]])
                            confidence = confidences[i]
                            object_counts[label] = object_counts.get(label, 0) + 1
                            color = (255, 191, 0) if label == "cell phone" else (0, 255, 0)
                            
                            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                            cv2.putText(frame, f"{label} {confidence:.2f}", (x, y - 10), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                    mask_placeholder.image(np.zeros((frame_height, frame_width), dtype=np.uint8), channels="GRAY")

                    if object_counts:
                        counts_html = "".join([f"<li style='font-size:18px; margin-bottom:5px;'>🟢 <b>{k}</b>: {v}</li>" for k, v in object_counts.items()])
                        counts_placeholder.markdown(f"<ul>{counts_html}</ul>", unsafe_allow_html=True)
                    else:
                        counts_placeholder.markdown("<p style='color:grey; font-style:italic;'>No objects detected</p>", unsafe_allow_html=True)

                if mode != "Object Detection & Counting":
                    counts_placeholder.write("")

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(frame_rgb, channels="RGB")

                time.sleep(0.01)

            cap.release()
    else:
        st.info("💡 Select your connection mode and check **Start Local Webcam Feed** to begin streaming.")
