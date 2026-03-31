# Real-Time Hand Gesture Controller ✋🎥

A Computer Vision project that captures your live webcam feed and detects your hands in real-time, drawing the 21 key hand landmarks dynamically!

This project uses Python, OpenCV, and Google's MediaPipe framework for blazingly fast inference on standard CPUs.

## 🚀 Features
- **Real-Time Hand Tracking:** Instantly detects the presence of hands in the frame.
- **Landmark Mapping:** Precisely tracks 21 individual joints/points on a hand.
- **FPS Counter:** Tracks performance natively on-screen.
- **Index Finger Tracking:** Specifically highlights and tracks the coordinates of the index fingertip.

## 📦 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone <YOUR-GITHUB-REPO-URL>
   cd cv-project
   ```

2. **Create a virtual environment (Optional but Recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On macOS/Linux
   ```

3. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 🎮 How to Run

Simply execute the main script:
```bash
python main.py
```

*Note: The script uses webcam `0` by default. If your Mac webcam does not trigger, please check system permissions for terminal webcams.*

Press `q` on the opened window to exit the application properly.

## 🧠 Technologies Used
* **OpenCV:** For video capturing, frame processing, and UI drawing.
* **MediaPipe:** Powerful machine learning solutions framework for the actual hand landmark inference.
* **Python 3:** Core programming language.
