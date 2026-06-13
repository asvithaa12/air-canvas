class GestureDetector:
    """
    Analyzes hand landmarks to detect finger states and active gestures.
    """
    def __init__(self):
        # MediaPipe landmark indices for tips
        self.tip_ids = [4, 8, 12, 16, 20]

    def get_finger_states(self, lm_list: list[tuple[int, int]]) -> dict[str, bool]:
        """
        Determines if each finger is up (True) or down (False).
        Returns a dictionary: {'thumb': bool, 'index': bool, 'middle': bool, 'ring': bool, 'pinky': bool}
        """
        if len(lm_list) < 21:
            return {
                "thumb": False,
                "index": False,
                "middle": False,
                "ring": False,
                "pinky": False
            }

        fingers = {}
        
        # 1. Thumb detection
        # Determine hand orientation (left vs right hand in flipped space)
        # Using Index MCP (5) vs Pinky MCP (17) x-coordinates
        if lm_list[5][0] < lm_list[17][0]:
            # Left hand palm facing camera, or right hand back facing camera
            # Thumb is on the left side
            fingers["thumb"] = lm_list[4][0] < lm_list[3][0]
        else:
            # Right hand palm facing camera, or left hand back facing camera
            # Thumb is on the right side
            fingers["thumb"] = lm_list[4][0] > lm_list[3][0]

        # 2. Other 4 fingers (Index, Middle, Ring, Pinky)
        # For these fingers, we check if the tip is above (smaller y) the PIP joint (tip_id - 2)
        finger_names = ["index", "middle", "ring", "pinky"]
        for i, name in enumerate(finger_names):
            tip_id = self.tip_ids[i + 1]
            pip_id = tip_id - 2 # e.g. for Index (8), PIP is 6
            # Note: Screen Y decreases upwards, so tip.y < pip.y means finger is raised
            fingers[name] = lm_list[tip_id][1] < lm_list[pip_id][1]

        return fingers

    def detect_mode(self, fingers: dict[str, bool]) -> str:
        """
        Identifies active mode based on finger configuration.
        - 'drawing': Only the index finger is raised.
        - 'selection': Index and Middle fingers are raised.
        - 'none': Other configurations.
        """
        index_up = fingers.get("index", False)
        middle_up = fingers.get("middle", False)
        ring_up = fingers.get("ring", False)
        pinky_up = fingers.get("pinky", False)
        thumb_up = fingers.get("thumb", False)

        # Drawing Mode: Only index finger is raised
        if index_up and not middle_up and not ring_up and not pinky_up:
            return "drawing"
        
        # Selection Mode: Index and Middle fingers are raised
        elif index_up and middle_up and not ring_up and not pinky_up:
            return "selection"
            
        return "none"
