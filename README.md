# Live Webcam Drawing & Moving Object Detection

A real-time computer vision application built with OpenCV, Streamlit, and Python that captures webcam video, detects motion, tracks target colors, detects objects with YOLOv4-tiny, and lets you draw directly in the air.

This repository includes:
* A standalone desktop OpenCV application (`app.py`)
* A web interface for local or cloud deployment (`streamlit_app.py`)
* An interactive Jupyter Notebook (`moving_object_detection_drawing.ipynb`) for learning underlying algorithms.

---

## Features

The application supports three interactive modes:

### 1. Air Canvas (Color Tracking Mode)
* **HSV Color-Based Tracking:** Tracks the centroid of a user-defined colored object (e.g., a blue pen cap, a green marker, or a bright card).
* **On-Screen Interactive Menu:** Select colors (Blue, Green, Red, Yellow), clear the canvas, or use the Eraser directly by hover-touching the buttons at the top of the frame.
* **Persistent Canvas:** Drawings stay on screen as long as you want, overlaid seamlessly over your camera feed.
* **Interactive Calibration:** Tune Hue, Saturation, and Value thresholds in real-time with sliders to isolate your object.

### 2. Motion Trail Detection (Motion Tracking Mode)
* **Frame Differencing:** Compares successive video frames using absolute difference and binary thresholding to detect movement.
* **Bounding Boxes:** Automatically draws green bounding rectangles around any moving objects (people, hands, pets).
* **Motion Trajectory Trail:** Traces the path of the largest moving object with a fading orange trail, letting you paint through motion.

### 3. Object Detection & Counting Mode
* **YOLOv4-Tiny Integration:** Automatically loads lightweight YOLO weights to detect and track everyday objects (cell phones, bottles, persons, etc.).
* **Real-time Item Tally:** Real-time object counting displayed in UI status panels.

---

## Setup & Installation

### Prerequisites
* Python 3.8 or higher
* A working webcam

### Steps

1. **Clone or Navigate to the Directory:**
   ```bash
   cd "Live Webcam Drawing using OpenCV"
   ```

2. **Create a Virtual Environment:**
   ```bash
   python -m venv .venv
   ```

3. **Activate the Environment:**
   * **Windows (PowerShell):**
     ```powershell
     .venv\Scripts\Activate.ps1
     ```
   * **Windows (CMD):**
     ```cmd
     .venv\Scripts\activate.bat
     ```
   * **macOS/Linux:**
     ```bash
     source .venv/bin/activate
     ```

4. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

### 1. Run the Desktop OpenCV App
Execute the main desktop GUI script:
```bash
python app.py
```
This opens two windows:
1. **Live Webcam Drawing & Motion Detection**: Main feed containing camera stream, drawing canvas, and on-screen buttons.
2. **HSV Color Calibration**: Contains trackbars for adjusting tracking colors or showing motion/YOLO status.

### 2. Run the Streamlit Web Application
Execute the Streamlit web interface locally:
```bash
streamlit run streamlit_app.py
```
This opens an interactive browser UI at `http://localhost:8501`.

### 3. Run the Jupyter Notebook
Open the interactive notebook to learn how the processing works step-by-step:
```bash
jupyter notebook moving_object_detection_drawing.ipynb
```

---

## Cloud Deployment (Streamlit Cloud / Hugging Face Spaces)

This project is configured and ready for 1-click cloud deployment on platforms such as **Streamlit Community Cloud** or **Hugging Face Spaces**:

1. **System Dependencies:** `packages.txt` is provided in the repository to automatically install required Linux OpenGL libraries (`libgl1-mesa-glx`, `libglib2.0-0`).
2. **Browser Webcam Streaming:** When deployed to the web cloud, select **Cloud WebRTC Stream (Browser Camera)** in the Streamlit sidebar to stream video directly from the client's web browser using `streamlit-webrtc`.

---

## Keyboard Controls (Desktop App `app.py`)

Keep these controls in mind while the main video feed window is active:

| Key | Action | Description |
| :---: | :--- | :--- |
| **`m`** | **Toggle Mode** | Switches between Air Canvas, Motion Trail, and Object Detection. |
| **`c`** | **Clear** | Clears all persistent canvas drawings and active motion trails. |
| **`u`** | **Brush Size Up** | Increases brush thickness (maximum 30px). |
| **`d`** | **Brush Size Down** | Decreases brush thickness (minimum 1px). |
| **`q`** / **`ESC`** | **Quit** | Closes webcam streams and exits cleanly. |
