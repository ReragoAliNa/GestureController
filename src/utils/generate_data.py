import cv2
import numpy as np
import random
import os
from src.ml.gesture_classifier import GestureClassifier

def generate_hand_landmarks(gesture_type, noise_level=0.02):
    """
    Generates synthetic 21-point hand landmarks for specific gestures.
    Coordinates are normalized (0-1).
    """
    # Base Layout (Right Hand approximate)
    # Wrist at (0.5, 0.9)
    landmarks = np.zeros((21, 3)) # x, y, z (z unused but structure kept)
    
    # Common Keypoints
    wrist = np.array([0.5, 0.9])
    
    # Palm Center (MCPs approx)
    # 0: Wrist
    # 1-4: Thumb
    # 5-8: Index
    # 9-12: Middle
    # 13-16: Ring
    # 17-20: Pinky
    
    # Approximate MCP positions (Knuckles)
    mcp_index = np.array([0.45, 0.6])
    mcp_middle = np.array([0.5, 0.58])
    mcp_ring = np.array([0.55, 0.6])
    mcp_pinky = np.array([0.6, 0.63])
    mcp_thumb = np.array([0.4, 0.7]) # CMC
    
    # Setup Base Finger structures (Joints)
    # We only really care about Tips vs PIPs for the heuristic "Fingers Up", 
    # but for ML we need the shape.
    
    # --- Helper to extend finger ---
    def extend_finger(mcp, angle_deg, length=0.25):
        # 3 segments
        rad = np.radians(angle_deg)
        vec = np.array([np.sin(rad), -np.cos(rad)]) # Up is -y
        
        pip = mcp + vec * (length * 0.4)
        dip = pip + vec * (length * 0.3)
        tip = dip + vec * (length * 0.3)
        return [mcp, pip, dip, tip]

    # --- Helper to curl finger ---
    def curl_finger(mcp, angle_deg, length=0.2):
        # Curl compacts the y, extends slightly z (ignored) 
        # For 2D, a fist puts tips close to MCP
        rad = np.radians(angle_deg)
        # Curled means tip is roughly at mcp position or slightly below
        pip = mcp + np.array([0, -0.05])
        dip = pip + np.array([0, 0.03]) # Folding back
        tip = mcp + np.array([0, 0.05]) # Touching palm
        return [mcp, pip, dip, tip]

    # --- GESTURE DEFINITIONS ---
    fingers = []
    
    # Thumb (Always quasi-open for these simplified poses or tucked)
    # Treated separately usually
    thumb_tips = extend_finger(np.array([0.4, 0.8]), -45, 0.2) # Default Open-ish
    
    ind_f, mid_f, ring_f, pinky_f = None, None, None, None
    
    if gesture_type == "SLIDER": # Index Up
        ind_f = extend_finger(mcp_index, 0)
        mid_f = curl_finger(mcp_middle, 0)
        ring_f = curl_finger(mcp_ring, 0)
        pinky_f = curl_finger(mcp_pinky, 0)
        
    elif gesture_type == "MEDIA": # Peace (Index + Middle)
        ind_f = extend_finger(mcp_index, -15)
        mid_f = extend_finger(mcp_middle, 15)
        ring_f = curl_finger(mcp_ring, 0)
        pinky_f = curl_finger(mcp_pinky, 0)
        
    elif gesture_type == "LOCK": # Rock (Index + Pinky)
        ind_f = extend_finger(mcp_index, -15)
        mid_f = curl_finger(mcp_middle, 0)
        ring_f = curl_finger(mcp_ring, 0)
        pinky_f = extend_finger(mcp_pinky, 15)
        
    elif gesture_type == "MUTE": # Fist (All Closed)
        thumb_tips = curl_finger(np.array([0.4, 0.7]), -45) # Tucked thumb
        ind_f = curl_finger(mcp_index, 0)
        mid_f = curl_finger(mcp_middle, 0)
        ring_f = curl_finger(mcp_ring, 0)
        pinky_f = curl_finger(mcp_pinky, 0)
        
    elif gesture_type == "MAX": # Open (All Open)
        thumb_tips = extend_finger(np.array([0.35, 0.75]), -60, 0.25)
        ind_f = extend_finger(mcp_index, -10)
        mid_f = extend_finger(mcp_middle, 0)
        ring_f = extend_finger(mcp_ring, 10)
        pinky_f = extend_finger(mcp_pinky, 20)
        
    elif gesture_type == "NEGATIVE": # Random / Relaxed / Weird
        # Just a relaxed half-curl
        thumb_tips = extend_finger(np.array([0.4, 0.8]), -30, 0.2)
        ind_f = extend_finger(mcp_index, 0, 0.15) # Half open
        # Scramble slightly
        mid_f = curl_finger(mcp_middle, 0)
        ring_f = extend_finger(mcp_ring, 10, 0.15)
        pinky_f = curl_finger(mcp_pinky, 0)
        
    # Assemble
    all_points = [wrist] 
    for f in [thumb_tips, ind_f, mid_f, ring_f, pinky_f]:
        all_points.extend(f)  # 4 points each * 5 = 20 + 1 wrist = 21

    # Convert to standard list format used by app [[id, x, y], ...]
    # And add Noise + Scale to image size
    w, h = 640, 480
    lm_list = []
    
    for i, pt in enumerate(all_points):
        # Add noise
        nx = pt[0] + random.uniform(-noise_level, noise_level)
        ny = pt[1] + random.uniform(-noise_level, noise_level)
        
        # Scale to pixels
        cx, cy = int(nx * w), int(ny * h)
        lm_list.append([i, cx, cy])
        
    return lm_list

def generate_dataset():
    classifier = GestureClassifier()
    
    print("Generating synthetic dataset...")
    
    # Define targets
    # 0=Neg, 1=Slider, 2=Media, 3=Lock, 4=Mute, 5=Max
    targets = [
        (0, "NEGATIVE", 30),
        (1, "SLIDER", 30),
        (2, "MEDIA", 30),
        (3, "LOCK", 30),
        (4, "MUTE", 30),
        (5, "MAX", 30)
    ]
    
    for label_id, name, count in targets:
        print(f"Generating {count} samples for {name}...")
        for _ in range(count):
            lm_list = generate_hand_landmarks(name)
            classifier.log_data(lm_list, label_id)
            
    print("Data generation complete.")
    print("Training model...")
    classifier.train()
    print("Done!")

if __name__ == "__main__":
    generate_dataset()
