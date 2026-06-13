import cv2
import numpy as np
import os
import time
from utils import create_directory_if_not_exists, COLOR_WHITE, COLOR_BLACK

class CanvasManager:
    """
    Manages the drawing canvas, toolbar rendering, tool/color selections,
    image blending, and saving functionality.
    """
    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height
        
        # 4-channel transparent drawing canvas (RGBA)
        self.canvas = np.zeros((height, width, 4), dtype=np.uint8)
        
        # Tools & State variables
        self.active_tool = "brush" # "brush" or "eraser"
        self.brush_color = (255, 50, 50) # Default: Blue (BGR)
        self.brush_size = 10
        self.eraser_size = 50
        
        # Interactive selection (dwell timer)
        self.hover_button_idx = -1
        self.hover_timer = 0
        self.dwell_threshold = 15 # frames required to select
        
        # Feedback notifications
        self.notification_text = ""
        self.notification_expiry = 0.0

        # Create saved directory
        self.saved_dir = os.path.join(os.getcwd(), "saved")
        create_directory_if_not_exists(self.saved_dir)

        # Initialize buttons
        self.init_buttons(width)

    def init_buttons(self, w: int):
        """
        Calculate toolbar button positions adaptively.
        """
        num_buttons = 8
        padding = 12
        y1, y2 = 12, 78
        btn_w = (w - (num_buttons + 1) * padding) // num_buttons
        
        # BGR Colors for buttons
        self.buttons = [
            {"name": "Blue", "x1": padding + 0*(btn_w+padding), "y1": y1, "x2": padding + 0*(btn_w+padding) + btn_w, "y2": y2, "color": (255, 50, 50), "type": "color", "action": "color_blue", "text_color": (255, 255, 255)},
            {"name": "Green", "x1": padding + 1*(btn_w+padding), "y1": y1, "x2": padding + 1*(btn_w+padding) + btn_w, "y2": y2, "color": (50, 200, 50), "type": "color", "action": "color_green", "text_color": (255, 255, 255)},
            {"name": "Red", "x1": padding + 2*(btn_w+padding), "y1": y1, "x2": padding + 2*(btn_w+padding) + btn_w, "y2": y2, "color": (50, 50, 240), "type": "color", "action": "color_red", "text_color": (255, 255, 255)},
            {"name": "Yellow", "x1": padding + 3*(btn_w+padding), "y1": y1, "x2": padding + 3*(btn_w+padding) + btn_w, "y2": y2, "color": (50, 220, 240), "type": "color", "action": "color_yellow", "text_color": (0, 0, 0)},
            {"name": "Black", "x1": padding + 4*(btn_w+padding), "y1": y1, "x2": padding + 4*(btn_w+padding) + btn_w, "y2": y2, "color": (20, 20, 20), "type": "color", "action": "color_black", "text_color": (255, 255, 255)},
            {"name": "Eraser", "x1": padding + 5*(btn_w+padding), "y1": y1, "x2": padding + 5*(btn_w+padding) + btn_w, "y2": y2, "color": (100, 100, 100), "type": "tool", "action": "tool_eraser", "text_color": (255, 255, 255)},
            {"name": "Clear", "x1": padding + 6*(btn_w+padding), "y1": y1, "x2": padding + 6*(btn_w+padding) + btn_w, "y2": y2, "color": (50, 50, 180), "type": "action", "action": "action_clear", "text_color": (255, 255, 255)},
            {"name": "Save", "x1": padding + 7*(btn_w+padding), "y1": y1, "x2": padding + 7*(btn_w+padding) + btn_w, "y2": y2, "color": (150, 80, 30), "type": "action", "action": "action_save", "text_color": (255, 255, 255)},
        ]

    def draw_rounded_rectangle(self, img, top_left: tuple[int, int], bottom_right: tuple[int, int], radius: int, color: tuple, thickness: int = -1):
        """
        Draw a rounded rectangle using OpenCV shapes.
        """
        x1, y1 = top_left
        x2, y2 = bottom_right
        
        # Keep radius within limits
        w = x2 - x1
        h = y2 - y1
        r = min(radius, w // 2, h // 2)

        # Draw internal filled rectangles
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, thickness)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, thickness)
        
        # Draw 4 circles at corners
        cv2.circle(img, (x1 + r, y1 + r), r, color, thickness)
        cv2.circle(img, (x2 - r, y1 + r), r, color, thickness)
        cv2.circle(img, (x1 + r, y2 - r), r, color, thickness)
        cv2.circle(img, (x2 - r, y2 - r), r, color, thickness)

    def draw_centered_text(self, img, text: str, cx: int, cy: int, font, scale: float, color: tuple, thickness: int = 1):
        """
        Helper to draw centered text inside a bounding box.
        """
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
        tx = cx - tw // 2
        ty = cy + th // 2
        cv2.putText(img, text, (tx, ty), font, scale, color, thickness, cv2.LINE_AA)

    def show_notification(self, text: str, duration: float = 2.5):
        """
        Set up a visual temporary notification banner.
        """
        self.notification_text = text
        self.notification_expiry = time.time() + duration

    def draw_toolbar(self, display_frame):
        """
        Render the modern semi-transparent toolbar background and rounded buttons.
        """
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        text_thickness = 2
        
        # 1. Draw semi-transparent dark background for the toolbar (frosted look)
        overlay = display_frame.copy()
        cv2.rectangle(overlay, (0, 0), (self.width, 90), (35, 35, 35), -1)
        
        # Smooth line separator
        cv2.line(overlay, (0, 90), (self.width, 90), (70, 70, 70), 2)
        cv2.addWeighted(overlay, 0.75, display_frame, 0.25, 0, display_frame)

        # 2. Draw all buttons
        for idx, btn in enumerate(self.buttons):
            x1, y1, x2, y2 = btn["x1"], btn["y1"], btn["x2"], btn["y2"]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            
            # Check states
            is_hovered = (idx == self.hover_button_idx)
            
            # Determine if button is "Active"
            is_active = False
            if btn["type"] == "color" and self.active_tool == "brush" and self.brush_color == btn["color"]:
                is_active = True
            elif btn["type"] == "tool" and self.active_tool == "eraser":
                is_active = True

            # Visual feedback: active borders/glow
            if is_active:
                # Active highlight outer ring
                self.draw_rounded_rectangle(display_frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), 10, (0, 215, 255), -1)
            elif is_hovered:
                # Hover highlight outer ring (white)
                self.draw_rounded_rectangle(display_frame, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), 10, (230, 230, 230), -1)
            
            # Draw actual rounded button
            btn_color = btn["color"]
            if is_hovered and btn["type"] != "color":
                # Slightly brighten button background on hover
                btn_color = tuple(min(c + 30, 255) for c in btn_color)
                
            self.draw_rounded_rectangle(display_frame, (x1, y1), (x2, y2), 8, btn_color, -1)
            
            # Draw label
            self.draw_centered_text(display_frame, btn["name"], cx, cy, font, font_scale, btn["text_color"], text_thickness)

    def draw_brush_indicator(self, img, cursor_pos: tuple[int, int]):
        """
        Draw indicator showing current color and brush size at index tip.
        """
        x, y = cursor_pos
        # Don't draw indicator on toolbar area
        if y < 95:
            return
            
        color = (0, 0, 0) if self.active_tool == "eraser" else self.brush_color
        size = self.eraser_size if self.active_tool == "eraser" else self.brush_size
        
        # Visual indicator: outline circle and filled center
        cv2.circle(img, (x, y), size // 2, color, -1)
        cv2.circle(img, (x, y), (size // 2) + 2, (255, 255, 255), 1)

    def draw_dwell_progress(self, img, cursor_pos: tuple[int, int]):
        """
        Draw a rotating circular progress loading arc at the cursor when hovering over buttons.
        """
        if self.hover_button_idx != -1 and self.hover_timer > 0:
            x, y = cursor_pos
            angle_span = int((self.hover_timer / self.dwell_threshold) * 360)
            
            # Radial progress indicator around cursor
            cv2.ellipse(img, (x, y), (18, 18), -90, 0, angle_span, (0, 215, 255), 3, cv2.LINE_AA)

    def check_toolbar_hover(self, cursor_pos: tuple[int, int]) -> bool:
        """
        Check if selection cursor is hovering over any toolbar buttons.
        Updates dwell timer and handles click trigger when threshold reached.
        """
        x, y = cursor_pos
        
        # If cursor is not in toolbar area
        if y > 90:
            self.hover_button_idx = -1
            self.hover_timer = 0
            return False

        found_idx = -1
        for idx, btn in enumerate(self.buttons):
            if btn["x1"] <= x <= btn["x2"] and btn["y1"] <= y <= btn["y2"]:
                found_idx = idx
                break

        if found_idx == -1:
            self.hover_button_idx = -1
            self.hover_timer = 0
            return False

        # If hovering over the same button
        if found_idx == self.hover_button_idx:
            self.hover_timer += 1
            if self.hover_timer >= self.dwell_threshold:
                self.trigger_button_action(self.buttons[found_idx])
                self.hover_timer = 0 # reset timer after activation
        else:
            # Switched to a new button
            self.hover_button_idx = found_idx
            self.hover_timer = 1

        return True

    def trigger_button_action(self, btn: dict):
        """
        Execute actions associated with buttons.
        """
        action = btn["action"]
        name = btn["name"]
        
        if action.startswith("color_"):
            self.active_tool = "brush"
            self.brush_color = btn["color"]
            self.show_notification(f"Color: {name}")
            
        elif action == "tool_eraser":
            self.active_tool = "eraser"
            self.show_notification("Eraser Selected")
            
        elif action == "action_clear":
            self.clear_canvas()
            self.show_notification("Canvas Cleared")
            
        elif action == "action_save":
            self.save_drawing()

    def draw_on_canvas(self, prev_point: tuple[int, int], current_point: tuple[int, int]):
        """
        Draw a stroke on the transparent canvas.
        If tool is 'brush', draws the selected color.
        If tool is 'eraser', clears the path (overwrites with transparency).
        """
        if self.active_tool == "brush":
            # BGR color + Alpha=255
            color = (*self.brush_color, 255)
            thickness = self.brush_size
        else:
            # Transparency: BGRA = (0,0,0,0)
            color = (0, 0, 0, 0)
            thickness = self.eraser_size

        cv2.line(self.canvas, prev_point, current_point, color, thickness)

    def clear_canvas(self):
        """
        Reset drawing canvas to completely transparent.
        """
        self.canvas.fill(0)

    def save_drawing(self):
        """
        Save transparent canvas as a PNG in the saved directory.
        """
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"drawing_{timestamp}.png"
        filepath = os.path.join(self.saved_dir, filename)
        
        # Save the 4-channel image
        success = cv2.imwrite(filepath, self.canvas)
        if success:
            self.show_notification(f"Saved: {filename}")
        else:
            self.show_notification("Save Failed!")

    def blend_canvas(self, frame):
        """
        Composite drawing canvas onto webcam frame using alpha blending.
        """
        # Split drawing canvas into BGR and Alpha channels
        canvas_bgr = self.canvas[:, :, :3]
        canvas_alpha = self.canvas[:, :, 3] / 255.0
        
        # Expand alpha to 3 channels for element-wise multiplication
        alpha_3d = np.expand_dims(canvas_alpha, axis=2)
        
        # Blend: output = frame * (1 - alpha) + canvas_bgr * alpha
        blended = (frame * (1.0 - alpha_3d) + canvas_bgr * alpha_3d).astype(np.uint8)
        return blended

    def draw_notification_banner(self, display_frame):
        """
        Render active visual notification banner near bottom of frame if valid.
        """
        if time.time() < self.notification_expiry:
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            
            # Text size
            (tw, th), baseline = cv2.getTextSize(self.notification_text, font, font_scale, thickness)
            
            # Card boundaries
            padding_x, padding_y = 25, 12
            card_w = tw + 2 * padding_x
            card_h = th + 2 * padding_y
            
            # Position at bottom center
            cx = self.width // 2
            cy = self.height - 50
            
            x1 = cx - card_w // 2
            y1 = cy - card_h // 2
            x2 = cx + card_w // 2
            y2 = cy + card_h // 2
            
            # Draw semi-transparent card background
            overlay = display_frame.copy()
            self.draw_rounded_rectangle(overlay, (x1, y1), (x2, y2), 10, (20, 20, 20), -1)
            cv2.addWeighted(overlay, 0.85, display_frame, 0.15, 0, display_frame)
            
            # White outline
            self.draw_rounded_rectangle(display_frame, (x1, y1), (x2, y2), 10, (180, 180, 180), 1)
            
            # Text centered inside card
            self.draw_centered_text(display_frame, self.notification_text, cx, cy, font, font_scale, COLOR_WHITE, thickness)
