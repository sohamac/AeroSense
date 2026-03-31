import cv2
import mediapipe as mp
import urllib.request
import os

# MediaPipe on Python 3.13 requires the new Tasks API as `solutions` is legacy and not bundled for Mac ARM64.
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = "hand_landmarker.task"

if not os.path.exists(MODEL_PATH):
    print("Downloading hand landmarker model (first time setup)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

class HandTracker:
    def __init__(self, mode=False, max_hands=2, detection_con=0.5, track_con=0.5):
        self.mode = mode
        self.max_hands = max_hands
        
        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=VisionRunningMode.IMAGE,
            num_hands=self.max_hands,
            min_hand_detection_confidence=float(detection_con),
            min_hand_presence_confidence=float(track_con),
            min_tracking_confidence=float(track_con)
        )
        self.landmarker = HandLandmarker.create_from_options(options)
        self.results = None

    def find_hands(self, img, draw=True):
        """
        Processes the image and caches landmarks. 
        Drawing is handled by find_position to manually recreate skeleton logic.
        """
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # Convert to mediapipe image format
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        
        # Run inference
        self.results = self.landmarker.detect(mp_image)
        return img

    def find_position(self, img, hand_no=0, draw=True):
        """
        Returns a list of landmark positions for a specific hand and optionally draws the skeleton.
        """
        lm_list = []
        if self.results and self.results.hand_landmarks and len(self.results.hand_landmarks) > hand_no:
            hand_lms = self.results.hand_landmarks[hand_no]
            h, w, c = img.shape
            
            # Map normalized coordinates to pixel coordinates
            for id, lm in enumerate(hand_lms):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append([id, cx, cy])
                if draw:
                    cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)
            
            # Draw standard skeleton connections
            if draw:
                CONNECTIONS = [
                    (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
                    (0, 5), (5, 6), (6, 7), (7, 8),       # Index Finger
                    (5, 9), (9, 10), (10, 11), (11, 12),  # Middle Finger
                    (9, 13), (13, 14), (14, 15), (15, 16),# Ring Finger
                    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
                    (0, 17)                                # Palm base to Pinky base
                ]
                for p1, p2 in CONNECTIONS:
                    x1, y1 = int(hand_lms[p1].x * w), int(hand_lms[p1].y * h)
                    x2, y2 = int(hand_lms[p2].x * w), int(hand_lms[p2].y * h)
                    cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 2)
                    
        return lm_list
