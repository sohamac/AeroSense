import tkinter as tk
from tkinter import ttk
import cv2
from PIL import Image, ImageTk
import time
import math
import numpy as np
import os
from hand_tracker import HandTracker

class HandTrackerApp:
    def __init__(self, root, window_title="Hand Tracker Control Center"):
        self.root = root
        self.root.title(window_title)
        
        # UI Styling Strategy
        self.root.geometry("800x650")
        self.root.configure(bg="#2E3440")
        
        # State variables
        self.is_tracking = False
        self.cap = None
        
        # Engine variables
        self.tracker = HandTracker()
        self.p_time = 0
        self.smoothed_vol_per = -1
        self.last_vol_per = -1
        self.alpha = 0.15 # Resistance

        # Top Control Frame
        self.control_frame = tk.Frame(root, bg="#3B4252", pady=15)
        self.control_frame.pack(side=tk.TOP, fill=tk.X)
        
        # Title Label
        self.title_label = tk.Label(self.control_frame, text="Real-Time Hand Tracker", font=("Helvetica", 24, "bold"), fg="#eceff4", bg="#3B4252")
        self.title_label.pack()

        # Canvas for Video Frame (640x480 standard webcam res)
        self.canvas = tk.Canvas(root, width=640, height=480, bg="#2E3440", highlightthickness=0)
        self.canvas.pack(pady=20)
        
        # Buttons Frame
        self.btn_frame = tk.Frame(root, bg="#2E3440")
        self.btn_frame.pack(side=tk.TOP, fill=tk.X, pady=10)

        # Buttons
        self.btn_start = tk.Button(self.btn_frame, text="▶ Start Tracking", width=18, command=self.start_tracking, font=("Helvetica", 14))
        self.btn_start.pack(side=tk.LEFT, padx=70)

        self.btn_stop = tk.Button(self.btn_frame, text="⏹ Stop Tracking", width=18, command=self.stop_tracking, font=("Helvetica", 14))
        self.btn_stop.pack(side=tk.RIGHT, padx=70)
        
        # Status Label
        self.status_label = tk.Label(root, text="Status: Ready to Launch", font=("Helvetica", 14), fg="#88c0d0", bg="#2E3440")
        self.status_label.pack(side=tk.BOTTOM, pady=10)

        # Handle X window closure
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def start_tracking(self):
        if not self.is_tracking:
            self.status_label.config(text="Status: Starting Camera...")
            # Camera Setup (index 2 for native mac, 1 for virtual/continuity if tested, 0 for OBS)
            self.cap = cv2.VideoCapture(2)
            if not self.cap.isOpened():
                self.status_label.config(text="Status: Error! Could not open camera.")
                return
                
            self.is_tracking = True
            self.status_label.config(text="Status: Tracking Active - Ready for Gestures")
            self.update_video_stream()

    def stop_tracking(self):
        if self.is_tracking:
            self.is_tracking = False
            self.status_label.config(text="Status: Stopped")
            if self.cap is not None:
                self.cap.release()
            self.canvas.delete("all")

    def update_video_stream(self):
        if self.is_tracking:
            success, img = self.cap.read()
            if success:
                # Flip image horizontally for a perfectly mirrored view
                img = cv2.flip(img, 1)

                # Process the hand locations natively
                img = self.tracker.find_hands(img)
                lm_list = self.tracker.find_position(img, draw=False)
                
                display_vol = 0
                
                # Math and Gesture Logic over frame data
                if len(lm_list) != 0:
                    x1, y1 = lm_list[4][1], lm_list[4][2] # Thumb
                    x2, y2 = lm_list[8][1], lm_list[8][2] # Index
                    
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

                # Draw UI Elements directly onto the pixel frame before outputting
                vol_bar = np.interp(display_vol, [0, 100], [400, 150])
                cv2.rectangle(img, (50, 150), (85, 400), (0, 255, 0), 3) 
                cv2.rectangle(img, (50, int(vol_bar)), (85, 400), (0, 255, 0), cv2.FILLED) 
                cv2.putText(img, f'{int(display_vol)} %', (40, 450), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 3)

                c_time = time.time()
                fps = 1 / (c_time - self.p_time) if (c_time - self.p_time) > 0 else 0
                self.p_time = c_time

                cv2.putText(img, f"FPS: {int(fps)}", (10, 50), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)

                # VERY IMPORTANT: OpenCV parses BGR. PIL renders RGB. We must convert the color logic.
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Convert matrix frame into UI memory
                self.photo = ImageTk.PhotoImage(image=Image.fromarray(img_rgb))
                
                # Render to Tkinter screen canvas
                self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)

            # Re-schedule this function every 15ms safely allowing Tkinter to track button clicks at the same time
            self.root.after(15, self.update_video_stream)

    def on_closing(self):
        self.stop_tracking() # close camera lock safely
        self.root.destroy() # crush app

if __name__ == "__main__":
    root = tk.Tk()
    app = HandTrackerApp(root)
    root.mainloop()
