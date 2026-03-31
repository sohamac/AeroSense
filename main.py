import cv2
import time
from hand_tracker import HandTracker

def main():
    # Attempt to open the webcam index 1 since 0 is taken by OBS Virtual Camera
    # If 1 still doesn't open the FaceTime camera, you might need to change this to 2
    cap = cv2.VideoCapture(1)
    tracker = HandTracker()

    p_time = 0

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
        
        # Example logic: Print the tip of the index finger (ID: 8) coordinates
        if len(lm_list) != 0:
            x, y = lm_list[8][1], lm_list[8][2]
            cv2.circle(img, (x, y), 10, (0, 255, 0), cv2.FILLED) # highlight index finger
            cv2.putText(img, f"Index: ({x}, {y})", (10, 100), 
                        cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

        # Calculate Frame Rate
        c_time = time.time()
        fps = 1 / (c_time - p_time) if (c_time - p_time) > 0 else 0
        p_time = c_time

        # Display FPS
        cv2.putText(img, f"FPS: {int(fps)}", (10, 50), 
                    cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)

        # Show the final resulting image
        cv2.imshow("Hand Tracker Project", img)

        # Break loop with 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
