import cv2
import time
import math
import numpy as np
from hand_tracker import HandTracker

def main():
    # Attempt to open the webcam index 2 since 0 is OBS and 1 is iPhone Continuity Camera
    # This should default to the native FaceTime HD camera on the Mac
    cap = cv2.VideoCapture(2)
    tracker = HandTracker()

    p_time = 0
    
    # Volume control visualization variables
    vol_bar = 400
    vol_per = 0

    print("Starting webcam... Press 'q' to quit.")

    while True:
        success, img = cap.read()
        if not success:
            print("Failed to grab frame from webcam. Ensure it's not being used by another app.")
            break

        # Flip the image horizontally for a later selfie-view display
        img = cv2.flip(img, 1)

        # Find hands and draw landmarks
        img = tracker.find_hands(img)
        lm_list = tracker.find_position(img, draw=False)
        
        # Gesture Logic: The Pinch (Thumb to Index Finger)
        if len(lm_list) != 0:
            # The tip of the Thumb is ID #4, Tip of Index Finger is ID #8
            x1, y1 = lm_list[4][1], lm_list[4][2]
            x2, y2 = lm_list[8][1], lm_list[8][2]
            
            # Find the center point between the fingers
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            # Visuals: Draw points on the fingers and a connecting line
            cv2.circle(img, (x1, y1), 12, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (x2, y2), 12, (255, 0, 255), cv2.FILLED)
            cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)
            cv2.circle(img, (cx, cy), 12, (255, 0, 255), cv2.FILLED) # center point

            # Math: Calculate the absolute distance using Hypotenuse
            length = math.hypot(x2 - x1, y2 - y1)

            # Human hand distance roughly ranges from 20 (pinched) to 250 (spread fully open)
            # We map this length to our Volume Bar height in pixels (400 to 150)
            vol_bar = np.interp(length, [30, 250], [400, 150])
            
            # We map this length to a clean Percentage Number (0 to 100)
            vol_per = np.interp(length, [30, 250], [0, 100])

            # Changing the color of the central circle if fully pinched (distance < 30)
            if length < 30:
                cv2.circle(img, (cx, cy), 12, (0, 255, 0), cv2.FILLED)

        # Draw the beautiful Volume UI Bar background and fill
        cv2.rectangle(img, (50, 150), (85, 400), (0, 255, 0), 3) # Outline
        cv2.rectangle(img, (50, int(vol_bar)), (85, 400), (0, 255, 0), cv2.FILLED) # Moving fill block
        
        # Draw the live Volume Percentage text below the bar
        cv2.putText(img, f'{int(vol_per)} %', (40, 450), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 3)

        # Calculate Frame Rate
        c_time = time.time()
        fps = 1 / (c_time - p_time) if (c_time - p_time) > 0 else 0
        p_time = c_time

        # Display FPS in corner
        cv2.putText(img, f"FPS: {int(fps)}", (10, 50), 
                    cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)

        # Show the final resulting image window
        cv2.imshow("Hand Tracker Project", img)

        # Break loop with 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
