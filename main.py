import cv2
import sys
import time
from handtracker import HandTracker
from gestures import GestureDetector
from canvas import CanvasManager
from utils import FPSCounter, EMASmoother, COLOR_WHITE

def get_color_name(color_tuple: tuple[int, int, int]) -> str:
    """
    Map BGR color values back to user-friendly names for display.
    """
    if color_tuple == (255, 50, 50): return "Blue"
    if color_tuple == (50, 200, 50): return "Green"
    if color_tuple == (50, 50, 240): return "Red"
    if color_tuple == (50, 220, 240): return "Yellow"
    if color_tuple == (20, 20, 20): return "Black"
    return "Custom"

def main():
    print("Initializing Air Canvas AI...")
    
    # 1. Initialize Web Camera
    cap = cv2.VideoCapture(0)
    
    # Attempt to set frame width & height for high-resolution feed
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    if not cap.isOpened():
        print("[ERROR] Webcam could not be initialized. Please check connection.")
        sys.exit(1)
        
    # Read first frame to establish frame geometry
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Failed to read from webcam stream.")
        cap.release()
        sys.exit(1)
        
    h, w, c = frame.shape
    print(f"Webcam started successfully! Resolution: {w}x{h}")
    
    # 2. Initialize Core Modules
    hand_tracker = HandTracker(
        max_num_hands=1,
        min_detection_confidence=0.75,
        min_tracking_confidence=0.75
    )
    gesture_detector = GestureDetector()
    canvas_manager = CanvasManager(width=w, height=h)
    
    # Utilities
    fps_counter = FPSCounter()
    ema_smoother = EMASmoother(alpha=0.35)
    
    # Tracking points
    prev_point = None
    
    print("\nControls and Shortcuts:")
    print("---------------------------------")
    print(" Mode: Raise ONLY Index finger to DRAW")
    print(" Mode: Raise Index + Middle fingers to SELECT tools/colors")
    print(" Key S: Save current canvas as PNG")
    print(" Key C: Clear the canvas")
    print(" Key +/-: Adjust brush size")
    print(" Key Q: Quit application")
    print("---------------------------------\n")

    canvas_manager.show_notification("Welcome to Air Canvas!", duration=3.0)

    # 3. Main Frame Processing Loop
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Empty frame received. Skipping...")
            continue
            
        # Flip horizontally for mirrored feel
        frame = cv2.flip(frame, 1)
        
        # Calculate performance FPS
        fps = fps_counter.update()
        
        # Detect hands and landmarks
        frame = hand_tracker.find_hands(frame, draw=True)
        lm_list = hand_tracker.find_positions(frame)
        
        active_mode = "None"
        cursor_pos = None
        
        # 4. Gesture and drawing coordinates analysis
        if len(lm_list) > 0:
            fingers = gesture_detector.get_finger_states(lm_list)
            mode = gesture_detector.detect_mode(fingers)
            
            # Tip of Index finger (landmark 8)
            index_tip = lm_list[8]
            cursor_pos = index_tip
            
            if mode == "drawing":
                active_mode = "Drawing"
                # Smooth coordinates to remove finger jitter
                smooth_x, smooth_y = ema_smoother.smooth(*index_tip)
                
                # Check for new stroke start
                if prev_point is None:
                    prev_point = (smooth_x, smooth_y)
                
                # Draw on canvas
                canvas_manager.draw_on_canvas(prev_point, (smooth_x, smooth_y))
                prev_point = (smooth_x, smooth_y)
                
                # Reset hover states
                canvas_manager.hover_button_idx = -1
                canvas_manager.hover_timer = 0
                
            elif mode == "selection":
                active_mode = "Selection"
                # Stop drawing & reset smoother history
                prev_point = None
                ema_smoother.reset()
                
                # Manage toolbar selections
                canvas_manager.check_toolbar_hover(index_tip)
                
            else:
                # Other hands states - Standby
                prev_point = None
                ema_smoother.reset()
                canvas_manager.hover_button_idx = -1
                canvas_manager.hover_timer = 0
        else:
            # Hand not detected
            prev_point = None
            ema_smoother.reset()
            canvas_manager.hover_button_idx = -1
            canvas_manager.hover_timer = 0

        # 5. Composite Drawing Layer with camera feed
        blended_frame = canvas_manager.blend_canvas(frame)
        
        # 6. UI Overlays on display frame
        # Toolbar buttons
        canvas_manager.draw_toolbar(blended_frame)
        
        # Dwell progress circular bar
        if active_mode == "Selection" and cursor_pos is not None:
            canvas_manager.draw_dwell_progress(blended_frame, cursor_pos)
            
        # Draw brush size indicator at index tip
        if cursor_pos is not None:
            canvas_manager.draw_brush_indicator(blended_frame, cursor_pos)

        # Temporary status banner alerts
        canvas_manager.draw_notification_banner(blended_frame)
        
        # 7. Render bottom status bar information
        # Background
        cv2.rectangle(blended_frame, (0, h - 35), (w, h), (25, 25, 25), -1)
        cv2.line(blended_frame, (0, h - 35), (w, h - 35), (60, 60, 60), 1)
        
        # Text details
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        text_y = h - 12
        
        tool_display = "Eraser" if canvas_manager.active_tool == "eraser" else "Brush"
        color_display = "N/A" if canvas_manager.active_tool == "eraser" else get_color_name(canvas_manager.brush_color)
        brush_sz = canvas_manager.eraser_size if canvas_manager.active_tool == "eraser" else canvas_manager.brush_size
        
        status_text = f"FPS: {fps:.1f}  |  Mode: {active_mode}  |  Tool: {tool_display}  |  Color: {color_display}  |  Size: {brush_sz}"
        cv2.putText(blended_frame, status_text, (20, text_y), font, font_scale, (200, 200, 200), 1, cv2.LINE_AA)

        # Display window
        cv2.imshow("Air Canvas AI", blended_frame)
        
        # 8. Handle keyboard shortcuts
        key = cv2.waitKey(1) & 0xFF
        
        # 'q' key to exit
        if key == ord('q') or key == ord('Q'):
            print("Quitting Air Canvas...")
            break
            
        # 'c' key to clear drawing
        elif key == ord('c') or key == ord('C'):
            canvas_manager.clear_canvas()
            canvas_manager.show_notification("Canvas Cleared")
            
        # 's' key to save png
        elif key == ord('s') or key == ord('S'):
            canvas_manager.save_drawing()
            
        # '+' or '=' to increase brush size
        elif key == ord('+') or key == ord('='):
            if canvas_manager.active_tool == "brush":
                canvas_manager.brush_size = min(50, canvas_manager.brush_size + 2)
                canvas_manager.show_notification(f"Brush Size: {canvas_manager.brush_size}")
            else:
                canvas_manager.eraser_size = min(100, canvas_manager.eraser_size + 5)
                canvas_manager.show_notification(f"Eraser Size: {canvas_manager.eraser_size}")
                
        # '-' or '_' to decrease brush size
        elif key == ord('-') or key == ord('_'):
            if canvas_manager.active_tool == "brush":
                canvas_manager.brush_size = max(2, canvas_manager.brush_size - 2)
                canvas_manager.show_notification(f"Brush Size: {canvas_manager.brush_size}")
            else:
                canvas_manager.eraser_size = max(10, canvas_manager.eraser_size - 5)
                canvas_manager.show_notification(f"Eraser Size: {canvas_manager.eraser_size}")

    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    hand_tracker.close()
    print("Application closed successfully.")

if __name__ == "__main__":
    main()
