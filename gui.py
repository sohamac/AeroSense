import sys
import cv2
import time
import math
import numpy as np
import os
from PySide6.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QWidget
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QImage, QPixmap
from hand_tracker import HandTracker

class HandTrackerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AeroSense CV - Control Center")
        self.resize(800, 650)
        self.setStyleSheet("background-color: #2E3440; color: #eceff4;")

        # Engine states
        self.is_tracking = False
        self.cap = None
        self.tracker = HandTracker()
        self.p_time = 0
        self.smoothed_vol_per = -1
        self.last_vol_per = -1
        self.alpha = 0.15 # Resistance

        # Main Layout Setup
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # Title Banner
        title = QLabel("AeroSense CV Engine")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 24px; font-weight: bold; padding: 10px; color: #eceff4; background-color: #3B4252;")
        main_layout.addWidget(title)

        # Video Frame UI Container
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: #000000; min-height: 480px; min-width: 640px;")
        main_layout.addWidget(self.video_label)

        # Controls UI Layout
        controls_layout = QHBoxLayout()
        
        self.btn_start = QPushButton("▶ Start Tracking")
        self.btn_start.setStyleSheet("font-size: 16px; padding: 10px; background-color: #A3BE8C; color: black; border-radius: 5px;")
        self.btn_start.clicked.connect(self.start_tracking)
        controls_layout.addWidget(self.btn_start)

        self.btn_stop = QPushButton("⏹ Stop Tracking")
        self.btn_stop.setStyleSheet("font-size: 16px; padding: 10px; background-color: #BF616A; color: black; border-radius: 5px;")
        self.btn_stop.clicked.connect(self.stop_tracking)
        controls_layout.addWidget(self.btn_stop)

        main_layout.addLayout(controls_layout)

        # Status Tracker Display
        self.status_label = QLabel("Status: Ready to Launch")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("font-size: 14px; padding: 5px; color: #88c0d0;")
        main_layout.addWidget(self.status_label)

        # PySide Timer loop for fetching webcam frames cleanly
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_video_stream)

    def start_tracking(self):
        if not self.is_tracking:
            self.status_label.setText("Status: Starting Camera...")
            self.cap = cv2.VideoCapture(2)
            if not self.cap.isOpened():
                self.status_label.setText("Status: Error! Could not open camera.")
                return
            
            self.is_tracking = True
            self.status_label.setText("Status: Tracking Active - Ready for Gestures")
            # Pull camera loops aggressively for high FPS
            self.timer.start(15) 

    def stop_tracking(self):
        if self.is_tracking:
            self.is_tracking = False
            self.timer.stop()
            self.status_label.setText("Status: Stopped")
            if self.cap is not None:
                self.cap.release()
            self.video_label.clear()

    def update_video_stream(self):
        if not self.is_tracking:
            return

        success, img = self.cap.read()
        if success:
            img = cv2.flip(img, 1)
            img = self.tracker.find_hands(img)
            lm_list = self.tracker.find_position(img, draw=False)
            
            display_vol = 0
            
            if len(lm_list) != 0:
                x1, y1 = lm_list[4][1], lm_list[4][2] # Thumb ID 4
                x2, y2 = lm_list[8][1], lm_list[8][2] # Index ID 8
                
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                cv2.circle(img, (x1, y1), 12, (255, 0, 255), cv2.FILLED)
                cv2.circle(img, (x2, y2), 12, (255, 0, 255), cv2.FILLED)
                cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)
                cv2.circle(img, (cx, cy), 12, (255, 0, 255), cv2.FILLED)

                length = math.hypot(x2 - x1, y2 - y1)
                raw_vol_per = np.interp(length, [30, 250], [0, 100])

                if self.smoothed_vol_per == -1:
                    self.smoothed_vol_per = raw_vol_per

                self.smoothed_vol_per = (self.alpha * raw_vol_per) + ((1 - self.alpha) * self.smoothed_vol_per)

                if abs(self.smoothed_vol_per - self.last_vol_per) > 3.0:
                    os.system(f"osascript -e 'set volume output volume {int(self.smoothed_vol_per)}'")
                    self.last_vol_per = self.smoothed_vol_per

                if length < 30:
                    cv2.circle(img, (cx, cy), 12, (0, 255, 0), cv2.FILLED)
                    
                display_vol = self.smoothed_vol_per

            vol_bar = np.interp(display_vol, [0, 100], [400, 150])
            cv2.rectangle(img, (50, 150), (85, 400), (0, 255, 0), 3) 
            cv2.rectangle(img, (50, int(vol_bar)), (85, 400), (0, 255, 0), cv2.FILLED) 
            cv2.putText(img, f'{int(display_vol)} %', (40, 450), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 3)

            c_time = time.time()
            fps = 1 / (c_time - self.p_time) if (c_time - self.p_time) > 0 else 0
            self.p_time = c_time

            cv2.putText(img, f"FPS: {int(fps)}", (10, 50), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)

            # PySide specific fast image rendering conversion
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w, ch = img_rgb.shape
            bytes_per_line = ch * w
            q_img = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
            self.video_label.setPixmap(QPixmap.fromImage(q_img))

    def closeEvent(self, event):
        self.stop_tracking()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = HandTrackerApp()
    window.show()
    sys.exit(app.exec())
