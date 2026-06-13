import os
import time

# UI Color Constants (BGR format)
COLOR_BLUE = (255, 0, 0)
COLOR_GREEN = (0, 255, 0)
COLOR_RED = (0, 0, 255)
COLOR_YELLOW = (0, 255, 255)
COLOR_BLACK = (0, 0, 0)
COLOR_WHITE = (255, 255, 255)
COLOR_GRAY = (128, 128, 128)
COLOR_LIGHT_GRAY = (220, 220, 220)
COLOR_DARK_GRAY = (50, 50, 50)

class FPSCounter:
    """
    Measures frame rate (FPS) using moving average.
    """
    def __init__(self, avg_frames: int = 15):
        self.avg_frames = avg_frames
        self.times = []
        self.prev_time = time.time()
        self.fps = 0.0

    def update(self) -> float:
        """
        Record current frame time and return average FPS.
        """
        current_time = time.time()
        time_diff = current_time - self.prev_time
        self.prev_time = current_time

        # Avoid division by zero
        if time_diff > 0:
            self.times.append(time_diff)
            if len(self.times) > self.avg_frames:
                self.times.pop(0)
            
            avg_time = sum(self.times) / len(self.times)
            self.fps = 1.0 / avg_time if avg_time > 0 else 0.0
            
        return self.fps

    def get_fps(self) -> float:
        """
        Get current average FPS.
        """
        return self.fps


class EMASmoother:
    """
    Applies Exponential Moving Average (EMA) to smooth 2D coordinate points.
    Formula: S_t = alpha * X_t + (1 - alpha) * S_{t-1}
    """
    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha
        self.prev_point = None

    def smooth(self, x: int, y: int) -> tuple[int, int]:
        """
        Apply smoothing to the current coordinate. If there is no previous point,
        it starts tracking from the current point.
        """
        if self.prev_point is None:
            self.prev_point = (x, y)
            return x, y
        
        prev_x, prev_y = self.prev_point
        smooth_x = self.alpha * x + (1.0 - self.alpha) * prev_x
        smooth_y = self.alpha * y + (1.0 - self.alpha) * prev_y
        
        self.prev_point = (smooth_x, smooth_y)
        return int(round(smooth_x)), int(round(smooth_y))

    def reset(self):
        """
        Reset historical state (useful when hand is lost or stroke breaks).
        """
        self.prev_point = None


def create_directory_if_not_exists(directory_path: str) -> bool:
    """
    Ensures directory exists. Returns True if created/exists, False otherwise.
    """
    try:
        if not os.path.exists(directory_path):
            os.makedirs(directory_path)
        return True
    except Exception as e:
        print(f"Error creating directory {directory_path}: {e}")
        return False
