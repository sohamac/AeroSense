import cv2
import time
import math
import numpy as np
import os
from hand_tracker import HandTracker

def main():
    # Attempt to open the webcam index 2 since 0 is OBS and 1 is iPhone Continuity Camera
    # This should default to the native FaceTime HD camera on the Mac
    cap = cv2.VideoCapture(2)
    tracker = HandTracker()

    p_time = 0
    
    # Volume control smoothing variables
    vol_bar = 400
    smoothed_vol_per = -1
    last_vol_per = -1 
    alpha = 0.15 # This is the "Resistance" factor! (Lower = more stable but slower, Higher = more twitchy)

    print("Starting webcam... Press 'q' to quit.")

    while True:
        success, img = cap.read()
        if not success:
            print("Failed to grab frame from webcam. Ensure it's not being used by another app.")
            break

        img = cv2.flip(img, 1)

        img = tracker.find_hands(img)
        lm_list = tracker.find_position(img, draw=False)
        
        display_vol = 0 # Default visual fallback
        
        if len(lm_list) != 0:
            x1, y1 = lm_list[4][1], lm_list[4][2] # Thumb tip
            x2, y2 = lm_list[8][1], lm_list[8][2] # Index tip
            
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            cv2.circle(img, (x1, y1), 12, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (x2, y2), 12, (255, 0, 255), cv2.FILLED)
            cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)
            cv2.circle(img, (cx, cy), 12, (255, 0, 255), cv2.FILLED)

            length = math.hypot(x2 - x1, y2 - y1)
            
            # Map distance to percentage natively
            raw_vol_per = np.interp(length, [30, 250], [0, 100])

            # Apply "Resistance" via Exponential Moving Average to smooth out hand jitter
            if smoothed_vol_per == -1:
                smoothed_vol_per = raw_vol_per # First time snapping
                
            smoothed_vol_per = (alpha * raw_vol_per) + ((1 - alpha) * smoothed_vol_per)

            # Call Mac OS only when the smoothed resistance volume moves significantly (drag threshold)
            if abs(smoothed_vol_per - last_vol_per) > 3.0:
                os.system(f"osascript -e 'set volume output volume {int(smoothed_vol_per)}'")
                last_vol_per = smoothed_vol_per

            if length < 30:
                cv2.circle(img, (cx, cy), 12, (0, 255, 0), cv2.FILLED)
                
            display_vol = smoothed_vol_per

        # Convert smoothed percentage back to beautiful UI visual bar on screen
        vol_bar = np.interp(display_vol, [0, 100], [400, 150])

        cv2.rectangle(img, (50, 150), (85, 400), (0, 255, 0), 3) 
        cv2.rectangle(img, (50, int(vol_bar)), (85, 400), (0, 255, 0), cv2.FILLED) 
        
        cv2.putText(img, f'{int(display_vol)} %', (40, 450), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 3)

        c_time = time.time()
        fps = 1 / (c_time - p_time) if (c_time - p_time) > 0 else 0
        p_time = c_time

        cv2.putText(img, f"FPS: {int(fps)}", (10, 50), 
                    cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)

        cv2.imshow("AeroSense CV Terminal", img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
