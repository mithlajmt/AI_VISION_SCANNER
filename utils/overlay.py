import cv2
import numpy as np

def overlay_transparent(background, overlay, x, y):
    """
    Overlays a transparent PNG image onto a background image at (x, y).
    Handles out-of-bounds cases.
    """
    bg_h, bg_w, bg_channels = background.shape
    ol_h, ol_w, ol_channels = overlay.shape

    if x >= bg_w or y >= bg_h:
        return background

    if x + ol_w > bg_w:
        ol_w = bg_w - x
        overlay = overlay[:, :ol_w]

    if y + ol_h > bg_h:
        ol_h = bg_h - y
        overlay = overlay[:ol_h]
        
    if x < 0:
        overlay = overlay[:, abs(x):]
        ol_w = overlay.shape[1]
        x = 0
        
    if y < 0:
        overlay = overlay[abs(y):]
        ol_h = overlay.shape[0]
        y = 0

    if overlay.shape[2] == 4:
        alpha = overlay[:, :, 3] / 255.0
        alpha = np.expand_dims(alpha, axis=2)
        rgb_overlay = overlay[:, :, :3]
        
        bg_roi = background[y:y+ol_h, x:x+ol_w]
        
        blended = (rgb_overlay * alpha + bg_roi * (1.0 - alpha)).astype(np.uint8)
        background[y:y+ol_h, x:x+ol_w] = blended
        
    return background

def apply_skeleton_mode(frame):
    """
    Applies a futuristic edge-detection (skeleton) view.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    
    # Create colored edges (e.g., cyan/green on black)
    edge_frame = np.zeros_like(frame)
    edge_frame[edges > 0] = [255, 255, 0] # Cyan edges
    
    # Optional: blur lines slightly for glow
    glow = cv2.GaussianBlur(edge_frame, (5, 5), 0)
    
    # Combine original frame heavily darkened with edges
    dark_frame = cv2.addWeighted(frame, 0.2, np.zeros_like(frame), 0, 0)
    skeleton = cv2.addWeighted(dark_frame, 1, glow, 0.8, 0)
    
    return skeleton
