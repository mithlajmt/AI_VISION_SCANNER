import cv2
import numpy as np
import time

def draw_hud_brackets(frame, x, y, w, h, color=(0, 255, 255), thickness=2, length=20):
    "Draws futuristic corner brackets for the bounding box."
    # Top-left
    cv2.line(frame, (x, y), (x + length, y), color, thickness)
    cv2.line(frame, (x, y), (x, y + length), color, thickness)
    # Top-right
    cv2.line(frame, (x + w, y), (x + w - length, y), color, thickness)
    cv2.line(frame, (x + w, y), (x + w, y + length), color, thickness)
    # Bottom-left
    cv2.line(frame, (x, y + h), (x + length, y + h), color, thickness)
    cv2.line(frame, (x, y + h), (x, y + h - length), color, thickness)
    # Bottom-right
    cv2.line(frame, (x + w, y + h), (x + w - length, y + h), color, thickness)
    cv2.line(frame, (x + w, y + h), (x + w, y + h - length), color, thickness)

def draw_scanning_line(frame, x, y, w, h, scan_y):
    "Draws a horizontal moving scanning line within the bounding box."
    line_y = y + scan_y
    if line_y > y + h:
        line_y = y + h
    elif line_y < y:
        line_y = y
    cv2.line(frame, (x, line_y), (x + w, line_y), (0, 255, 255), 2)
    
    # Add a faint glow / semi-transparent rectangle above the line
    overlay = frame.copy()
    glow_h = 20
    glow_y = max(y, line_y - glow_h)
    cv2.rectangle(overlay, (x, glow_y), (x + w, line_y), (0, 150, 150), -1)
    cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

def draw_hud_text(frame, text_lines, start_x, start_y, color=(0, 255, 0), font_scale=0.6, thickness=1):
    "Draws multiple lines of HUD text."
    y_offset = start_y
    for line in text_lines:
        cv2.putText(frame, line, (start_x, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)
        y_offset += 25

def draw_no_subject(frame, width, height):
    "Draws the fallback UI when no face is detected."
    text = "NO SUBJECT DETECTED"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.0
    thickness = 2
    color = (0, 0, 255) # Red warning
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    
    text_x = (width - text_size[0]) // 2
    text_y = (height + text_size[1]) // 2
    
    # Pulsing effect based on time
    pulse = int((np.sin(time.time() * 5) + 1) * 127) # 0 to 254
    color = (0, 0, pulse)
    
    cv2.putText(frame, text, (text_x, text_y), font, font_scale, color, thickness, cv2.LINE_AA)
    
    # Draw a center coordinate crosshair
    cx, cy = width // 2, height // 2
    s = 20
    cv2.line(frame, (cx - s, cy), (cx + s, cy), (0, 255, 0), 1)
    cv2.line(frame, (cx, cy - s), (cx, cy + s), (0, 255, 0), 1)
