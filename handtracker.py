import os
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Hand connections for drawing landmarks
HAND_CONNECTIONS = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index Finger
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle Finger
    (9, 10), (10, 11), (11, 12),
    # Ring Finger
    (13, 14), (14, 15), (15, 16),
    # Pinky Finger
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm joints
    (5, 9), (9, 13), (13, 17)
]

class HandTracker:
    """
    Wrapper for MediaPipe Tasks HandLandmarker to track a single hand and its 21 landmarks.
    """
    def __init__(self, 
                 model_path: str = "hand_landmarker.task",
                 max_num_hands: int = 1,
                 min_detection_confidence: float = 0.7, 
                 min_tracking_confidence: float = 0.7):
        
        self.model_path = model_path
        self._ensure_model_exists()
        
        # Configure the Hand Landmarker
        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_tracking_confidence
        )
        
        # Create the detector
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.results = None

    def _ensure_model_exists(self):
        """
        Download the model file if it is not present in the local directory.
        """
        if not os.path.exists(self.model_path):
            print(f"Downloading MediaPipe Hand Landmarker model to '{self.model_path}' (approx. 5.6 MB)...")
            url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            try:
                urllib.request.urlretrieve(url, self.model_path)
                print("Model downloaded successfully!")
            except Exception as e:
                print(f"[ERROR] Failed to download model: {e}")
                raise FileNotFoundError(
                    f"Model file '{self.model_path}' is missing and could not be downloaded. "
                    "Please download it manually from: "
                    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
                )

    def find_hands(self, frame, draw: bool = True):
        """
        Process BGR frame to detect hands. Optionally draw landmarks.
        """
        # Convert BGR frame to MediaPipe Image
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        
        # Run detection synchronously
        self.results = self.detector.detect(mp_image)
        
        # Draw landmarks if requested
        if draw and self.results.hand_landmarks:
            lm_list = self.find_positions(frame)
            if lm_list:
                # Draw connections with smooth lines
                for connection in HAND_CONNECTIONS:
                    pt1 = lm_list[connection[0]]
                    pt2 = lm_list[connection[1]]
                    cv2.line(frame, pt1, pt2, (0, 255, 0), 2, cv2.LINE_AA)
                # Draw joint circles
                for pt in lm_list:
                    cv2.circle(frame, pt, 4, (0, 0, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, pt, 5, (255, 255, 255), 1, cv2.LINE_AA)
        return frame

    def find_positions(self, frame) -> list[tuple[int, int]]:
        """
        Extract coordinates of all 21 landmarks for the first detected hand.
        Returns a list of tuples containing (x, y) pixel coordinates.
        Returns an empty list if no hand is detected.
        """
        lm_list = []
        if self.results and self.results.hand_landmarks:
            # We track the first hand
            my_hand = self.results.hand_landmarks[0]
            h, w, c = frame.shape
            
            for lm in my_hand:
                # Convert normalized coordinates to pixel values
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((cx, cy))
                
        return lm_list

    def close(self):
        """
        Release resource handles.
        """
        if hasattr(self, 'detector') and self.detector:
            self.detector.close()
