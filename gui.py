import sys
import cv2
import time
import math
import numpy as np
import os
from pynput.mouse import Button, Controller
from PySide6.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QWidget
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QImage, QPixmap
from hand_tracker import HandTracker

class HandTrackerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.mouse_controller = Controller()
        self.setWindowTitle("AeroSense CV - AirMouse Access Suite")
        self.resize(800, 750)
        self.setStyleSheet("background-color: #2E3440; color: #eceff4;")

        self.is_tracking = False
        self.cap = None
        self.tracker = HandTracker()
        self.p_time = 0
        
        self.mode = "VOLUME" 

        self.smoothed_vol_per = -1
        self.last_vol_per = -1
        self.alpha_vol = 0.15 

        # Screen bindings using QT Engine 
        screen_size = QApplication.primaryScreen().size()
        self.scr_w = screen_size.width()
        self.scr_h = screen_size.height()
        
        self.cam_w, self.cam_h = 640, 480
        self.frame_reduction = 120 
        self.smoothed_mouse_x = -1
        self.smoothed_mouse_y = -1
        self.alpha_mouse = 0.25 
        self.is_clicking = False
        self.is_right_clicking = False
        self.last_scroll_y = -1

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        title = QLabel("AeroSense CV Accessibility Engine")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 24px; font-weight: bold; padding: 10px; color: #eceff4; background-color: #3B4252;")
        main_layout.addWidget(title)
        
        # Mode Toggle 
        mode_layout = QHBoxLayout()
        self.lbl_mode = QLabel("Current Mode: VOLUME CONTROL")
        self.lbl_mode.setAlignment(Qt.AlignCenter)
        self.lbl_mode.setStyleSheet("font-size: 16px; font-weight: bold; color: #EBCB8B;")
        
        self.btn_toggle = QPushButton("🔄 Switch Tracking Mode")
        self.btn_toggle.setStyleSheet("font-size: 14px; padding: 5px; background-color: #D08770; color: black; border-radius: 3px;")
        self.btn_toggle.clicked.connect(self.toggle_mode)
        
        mode_layout.addWidget(self.lbl_mode)
        mode_layout.addWidget(self.btn_toggle)
        main_layout.addLayout(mode_layout)

        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: #000000; min-height: 480px; min-width: 640px;")
        main_layout.addWidget(self.video_label)

        controls_layout = QHBoxLayout()
        self.btn_start = QPushButton("▶ Start Camera")
        self.btn_start.setStyleSheet("font-size: 16px; padding: 10px; background-color: #A3BE8C; color: black; border-radius: 5px;")
        self.btn_start.clicked.connect(self.start_tracking)
        controls_layout.addWidget(self.btn_start)

        self.btn_stop = QPushButton("⏹ Stop Camera")
        self.btn_stop.setStyleSheet("font-size: 16px; padding: 10px; background-color: #BF616A; color: black; border-radius: 5px;")
        self.btn_stop.clicked.connect(self.stop_tracking)
        controls_layout.addWidget(self.btn_stop)

        main_layout.addLayout(controls_layout)

        self.status_label = QLabel("Status: Standby")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("font-size: 14px; padding: 5px; color: #88c0d0;")
        main_layout.addWidget(self.status_label)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_video_stream)

    def toggle_mode(self):
        if self.mode == "VOLUME":
            self.mode = "MOUSE"
            self.lbl_mode.setText("Current Mode: ACCESSIBILITY AIR-MOUSE")
            self.lbl_mode.setStyleSheet("font-size: 16px; font-weight: bold; color: #B48EAD;")
        else:
            self.mode = "VOLUME"
            self.lbl_mode.setText("Current Mode: VOLUME CONTROL")
            self.lbl_mode.setStyleSheet("font-size: 16px; font-weight: bold; color: #EBCB8B;")

    def start_tracking(self):
        if not self.is_tracking:
            self.status_label.setText("Status: Establishing Camera Thread...")
            self.cap = cv2.VideoCapture(2)
            if not self.cap.isOpened():
                self.status_label.setText("Status: Hardware Error! Could not open camera.")
                return
            
            self.is_tracking = True
            self.status_label.setText("Status: Engine Active - Analyzing Video Vectors")
            self.timer.start(10) 

    def stop_tracking(self):
        if self.is_tracking:
            self.is_tracking = False
            self.timer.stop()
            self.status_label.setText("Status: Tracking Loop Disengaged")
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
            
            if self.mode == "MOUSE":
                cv2.rectangle(img, (self.frame_reduction, self.frame_reduction), 
                             (self.cam_w - self.frame_reduction, self.cam_h - self.frame_reduction), (255, 0, 255), 2)
            
            if len(lm_list) != 0:
                x1, y1 = lm_list[4][1], lm_list[4][2] 
                x2, y2 = lm_list[8][1], lm_list[8][2] 
                
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                length = math.hypot(x2 - x1, y2 - y1)
                
                if self.mode == "VOLUME":
                    cv2.circle(img, (x1, y1), 12, (255, 0, 255), cv2.FILLED)
                    cv2.circle(img, (x2, y2), 12, (255, 0, 255), cv2.FILLED)
                    cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)
                    cv2.circle(img, (cx, cy), 12, (255, 0, 255), cv2.FILLED)

                    raw_vol_per = np.interp(length, [30, 250], [0, 100])

                    if self.smoothed_vol_per == -1:
                        self.smoothed_vol_per = raw_vol_per
                    self.smoothed_vol_per = (self.alpha_vol * raw_vol_per) + ((1 - self.alpha_vol) * self.smoothed_vol_per)

                    if abs(self.smoothed_vol_per - self.last_vol_per) > 3.0:
                        os.system(f"osascript -e 'set volume output volume {int(self.smoothed_vol_per)}'")
                        self.last_vol_per = self.smoothed_vol_per

                    if length < 30:
                        cv2.circle(img, (cx, cy), 12, (0, 255, 0), cv2.FILLED)
                        
                    vol_bar = np.interp(self.smoothed_vol_per, [0, 100], [400, 150])
                    cv2.rectangle(img, (50, 150), (85, 400), (0, 255, 0), 3) 
                    cv2.rectangle(img, (50, int(vol_bar)), (85, 400), (0, 255, 0), cv2.FILLED) 
                    cv2.putText(img, f'{int(self.smoothed_vol_per)} %', (40, 450), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 3)

                elif self.mode == "MOUSE":
                    x3, y3 = lm_list[12][1], lm_list[12][2] # Middle finger ID 12
                    length_middle = math.hypot(x3 - x1, y3 - y1) # Thumb to Middle
                    length_fingers = math.hypot(x3 - x2, y3 - y2) # Index to Middle (Scroll distance)
                    
                    cv2.circle(img, (x2, y2), 15, (0, 255, 255), cv2.FILLED)
                    
                    mapped_x = np.interp(x2, [self.frame_reduction, self.cam_w - self.frame_reduction], [0, self.scr_w])
                    mapped_y = np.interp(y2, [self.frame_reduction, self.cam_h - self.frame_reduction], [0, self.scr_h])
                    
                    if self.smoothed_mouse_x == -1:
                        self.smoothed_mouse_x, self.smoothed_mouse_y = mapped_x, mapped_y
                        
                    self.smoothed_mouse_x = self.alpha_mouse * mapped_x + (1 - self.alpha_mouse) * self.smoothed_mouse_x
                    self.smoothed_mouse_y = self.alpha_mouse * mapped_y + (1 - self.alpha_mouse) * self.smoothed_mouse_y
                    
                    # 1. Native Mouse Movement (Only if not scrolling)
                    if length_fingers > 45: 
                        try:
                            # Fixed X-axis mapping inversion here (removed scr_w subtraction)
                            self.mouse_controller.position = (int(self.smoothed_mouse_x), int(self.smoothed_mouse_y))
                        except:
                            pass 
                        self.last_scroll_y = -1 # Reset scroll memory when moving
                        
                    # 2. Natural Scroll Gesture (Index and Middle fingers touching)
                    else:
                        cv2.circle(img, (x2, y2), 15, (255, 255, 0), cv2.FILLED) # Yellow UI feedback
                        if self.last_scroll_y == -1:
                            self.last_scroll_y = y2
                            
                        dy = y2 - self.last_scroll_y
                        if abs(dy) > 5: # Scroll speed threshold
                            self.mouse_controller.scroll(0, -dy // 5)
                            self.last_scroll_y = y2

                    # 3. Left Click Command (Thumb and Index pinch)
                    if length < 30:
                        cv2.circle(img, (cx, cy), 15, (0, 255, 0), cv2.FILLED)
                        if not self.is_clicking:
                            self.mouse_controller.click(Button.left, 1)
                            self.is_clicking = True
                    else:
                        self.is_clicking = False
                        
                    # 4. Right Click Command (Thumb and Middle finger pinch)
                    if length_middle < 30:
                        cx3, cy3 = (x3 + x1) // 2, (y3 + y1) // 2
                        cv2.circle(img, (cx3, cy3), 15, (255, 0, 0), cv2.FILLED) # Blue UI feedback
                        if not self.is_right_clicking:
                            self.mouse_controller.click(Button.right, 1)
                            self.is_right_clicking = True
                    else:
                        self.is_right_clicking = False


            c_time = time.time()
            fps = 1 / (c_time - self.p_time) if (c_time - self.p_time) > 0 else 0
            self.p_time = c_time
            cv2.putText(img, f"FPS: {int(fps)}", (10, 50), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)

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
