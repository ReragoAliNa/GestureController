import cv2
import ctypes
import time
import numpy as np
import math
from src.core.hand_tracking import HandDetector, FaceDetector
from src.utils.volume_control import VolumeController
from src.ml.gesture_classifier import GestureClassifier

def run_app():
    # --- Configuration ---
    w_cam, h_cam = 640, 480
    smoothing_factor = 0.1
    
    # New Configs
    conf_threshold = 0.75 # ML Confidence Threshold
    face_hand_dist_thresh = 200 # Pixels (approx, depends on camera distance)
    wake_hold_time = 1.5 # Seconds to hold wake gesture
    
    # --- Initialization ---
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    cap.set(3, w_cam)
    cap.set(4, h_cam)

    detector = HandDetector(detection_con=0.7, max_hands=1)
    face_detector = FaceDetector(min_detection_con=0.5)
    vol_controller = VolumeController()
    classifier = GestureClassifier()
    
    min_vol, max_vol = vol_controller.get_volume_range()
    
    # State variables
    p_time = 0
    vol = 0
    vol_bar = 400
    vol_per = 0
    smooth_vol = min_vol
    last_set_vol = -1000
    
    vol_locked = False # Logic Lock
    system_sleeping = True # Wake-up State
    
    last_gesture_time = 0
    gesture_cooldown = 1.0
    
    current_gesture = "IDLE"
    gesture_start_time = 0
    
    # Stability Filter Variables
    candidate_mode = "IDLE"
    mode_stable_count = 0
    active_mode = "IDLE"
    exit_cooldown_ts = 0
    
    training_mode = False
    
    print("Gestural Controller Started.")
    print("Controls: 'q' to quit, 't' to toggle Training Mode.")
    print("Training Keys: 0=Negative, 1=Slider, 2=Media, 3=Lock, 4=Mute, 5=Max, 's' to Save Model.")

    while True:
        success, img = cap.read()
        if not success:
            print("Failed to read frame.")
            break
        
        # Mirror the image
        img = cv2.flip(img, 1)

        # A. Detect Faces
        img, faces = face_detector.find_faces(img, draw=True)
        face_center = None
        if faces:
            # Assume closest face (largest score or first)
            # Face format: [id, bbox, score]
            # bbox: [x, y, w, h]
            f_bbox = faces[0][1]
            face_center = (f_bbox[0] + f_bbox[2]//2, f_bbox[1] + f_bbox[3]//2)

        # B. Find Hands
        img = detector.find_hands(img)
        lm_list = detector.find_position(img, draw=False)

        # Default values
        frame_mode = "IDLE"
        debug_text = ""
        
        if len(lm_list) != 0:
            fingers = detector.fingers_up(lm_list)
            
            # --- 0. Geometric Rule: Face-Hand Distance ---
            hand_valid = True
            if face_center:
                # Hand Center (approx at wrist or palm) - using point 9 (Middle Finger MCP)
                hx, hy = lm_list[9][1], lm_list[9][2]
                dist = math.hypot(hx - face_center[0], hy - face_center[1])
                
                if dist < face_hand_dist_thresh:
                    hand_valid = False
                    cv2.line(img, (hx, hy), face_center, (0, 0, 255), 3)
                    debug_text = "FACE INTERFACE"
            
            if hand_valid:
                # --- 1. Determine Raw Frame Mode ---
                if time.time() < exit_cooldown_ts:
                    frame_mode = "COOLDOWN"
                elif training_mode:
                    cv2.putText(img, "TRAINING MODE ON", (150, 50), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
                    cv2.putText(img, "0=Neg, 1-5=Pos, 's'=Save", (50, 100), cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 0, 255), 2)
                else:
                    # Heuristic Rules
                    # LOCK (Rock)
                    if fingers[1] == 1 and fingers[2] == 0 and fingers[3] == 0 and fingers[4] == 1:
                        frame_mode = "LOCK"
                    
                    # MEDIA (Peace)
                    elif fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 0 and fingers[4] == 0:
                        frame_mode = "MEDIA"

                    # SLIDER (Index): Index Only
                    elif fingers[1] == 1 and fingers[2] == 0 and fingers[3] == 0 and fingers[4] == 0:
                        frame_mode = "SLIDER"

                    # MUTE (Fist)
                    elif fingers[1] == 0 and fingers[2] == 0 and fingers[3] == 0 and fingers[4] == 0:
                        frame_mode = "MUTE"

                    # MAX VOL (Open) -> also WAKE
                    elif fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 1 and fingers[4] == 1:
                        frame_mode = "MAX_VOL"

                    # ML Fallback
                    if frame_mode == "IDLE" and classifier.model is not None:
                        label, conf = classifier.predict(lm_list)
                        # Confidence Threshold
                        if conf > conf_threshold:
                            if label != "Negative" and label != "Unknown":
                                frame_mode = label.upper()
                                # Normalize names
                                if frame_mode == "PLAYPAUSE": frame_mode = "MEDIA"
                                if frame_mode == "MAXVOL": frame_mode = "MAX_VOL"
                        else:
                            debug_text = f"Low Conf: {int(conf*100)}%"

        # --- 2. Stability Filter ---
        if frame_mode == candidate_mode:
            mode_stable_count += 1
        else:
            candidate_mode = frame_mode
            mode_stable_count = 0
            
        # Verify Multiframe Confirmation (e.g. 5 frames)
        if mode_stable_count > 4:
            # Transitions
            if active_mode == "SLIDER" and candidate_mode != "SLIDER":
                exit_cooldown_ts = time.time() + 0.5
                active_mode = "COOLDOWN"
            else:
                active_mode = candidate_mode

        # --- 3. Wake-up / Sleep Logic ---
        # If sleeping, we only look for the Wake Gesture (e.g., MAX_VOL / Open Hand)
        target_mode = active_mode
        
        if system_sleeping:
            cv2.putText(img, "SLEEPING", (w_cam//2 - 100, h_cam//2), cv2.FONT_HERSHEY_PLAIN, 4, (100,100,100), 4)
            cv2.putText(img, "Hold OPEN hand to wake", (150, h_cam - 50), cv2.FONT_HERSHEY_PLAIN, 1.5, (200,200,200), 2)
            
            if target_mode == "MAX_VOL":
                if current_gesture != "WAKE_HOLD":
                    current_gesture = "WAKE_HOLD"
                    gesture_start_time = time.time()
                
                hold_time = time.time() - gesture_start_time
                # Visual Loading Bar for Wake
                bar_w = int(np.interp(hold_time, [0, wake_hold_time], [0, 200]))
                cv2.rectangle(img, (220, h_cam//2 + 20), (220 + bar_w, h_cam//2 + 40), (0, 255, 0), cv2.FILLED)
                
                if hold_time > wake_hold_time:
                    system_sleeping = False
                    current_gesture = "IDLE"
                    last_gesture_time = time.time() # Prevent immediate action
            else:
                current_gesture = "IDLE"
                
            # Skip other actions
            target_mode = "IDLE" 

        # --- 4. Action Execution (Active System) ---
        mode_text = f"Mode: {target_mode}"
        if target_mode == "COOLDOWN": mode_text = "Wait..."
        
        if not system_sleeping and target_mode != "IDLE":
            
            # A. Priority: LOCK Toggle
            if target_mode == "LOCK":
                if time.time() - last_gesture_time > gesture_cooldown:
                    vol_locked = not vol_locked
                    last_gesture_time = time.time()
                status = "LOCKED" if vol_locked else "UNLOCKED"
                color = (0, 0, 255) if vol_locked else (0, 255, 0)
                cv2.putText(img, status, (250, 250), cv2.FONT_HERSHEY_PLAIN, 3, color, 3)

            # B. Safety Block
            elif vol_locked:
                cv2.putText(img, "LOCKED", (300, 250), cv2.FONT_HERSHEY_PLAIN, 3, (0, 0, 255), 3)
                mode_text = "LOCKED"

            # C. Actions
            elif target_mode == "MEDIA":
                if time.time() - last_gesture_time > gesture_cooldown:
                    VK_MEDIA_PLAY_PAUSE = 0xB3
                    ctypes.windll.user32.keybd_event(VK_MEDIA_PLAY_PAUSE, 0, 0, 0)
                    ctypes.windll.user32.keybd_event(VK_MEDIA_PLAY_PAUSE, 0, 0x0002, 0)
                    last_gesture_time = time.time()
                    cv2.putText(img, "PLAY/PAUSE", (250, 250), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 0), 3)
            
            elif target_mode == "SLIDER":
                if len(lm_list) > 8:
                    x2, y2 = lm_list[8][1], lm_list[8][2]
                    
                    # Visuals
                    slider_top, slider_bottom = 100, 400
                    cv2.line(img, (50, slider_top), (50, slider_bottom), (0, 255, 0), 3)
                    
                    # Track & Set Volume
                    raw_per = np.interp(y2, [slider_top, slider_bottom], [100, 0])
                    snapped_per = round(raw_per / 10) * 10
                    target_vol = np.interp(snapped_per, [0, 100], [min_vol, max_vol])

                    if target_vol != last_set_vol:
                        vol_controller.set_volume(target_vol)
                        last_set_vol = target_vol
                    
                    vol_per = snapped_per
                    vol_bar = np.interp(snapped_per, [0, 100], [slider_bottom, slider_top])
                    
                    cv2.circle(img, (50, int(vol_bar)), 15, (0, 255, 0), cv2.FILLED)

            elif target_mode == "MUTE":
                if current_gesture != "MUTE_HOLD":
                    current_gesture = "MUTE_HOLD"
                    gesture_start_time = time.time()
                
                if time.time() - gesture_start_time > 0.5:
                    vol_controller.set_volume(min_vol)
                    last_set_vol = min_vol
                    vol_bar, vol_per = 400, 0
                    cv2.putText(img, "MUTE", (300, 250), cv2.FONT_HERSHEY_PLAIN, 3, (0, 0, 255), 3)

            elif target_mode == "MAX_VOL":
                if current_gesture != "MAX_HOLD":
                    current_gesture = "MAX_HOLD"
                    gesture_start_time = time.time()
                
                if time.time() - gesture_start_time > 0.5:
                    vol_controller.set_volume(max_vol)
                    last_set_vol = max_vol
                    vol_bar, vol_per = 100, 100
                    cv2.putText(img, "MAX VOL", (300, 250), cv2.FONT_HERSHEY_PLAIN, 3, (0, 255, 0), 3)
            
            else:
                current_gesture = "IDLE"

        # Display Mode & Debug
        cv2.putText(img, f"{mode_text} {debug_text}", (400, 50), cv2.FONT_HERSHEY_COMPLEX, 0.6, (255, 255, 0), 2)
            
        # 5. Draw HUD (Volume Bar)
        if not system_sleeping:
            cv2.rectangle(img, (50, 100), (85, 400), (30, 30, 30), cv2.FILLED)
            cv2.rectangle(img, (50, 100), (85, 400), (255, 255, 255), 2)
            cv2.rectangle(img, (50, int(vol_bar)), (85, 400), (0, 255, 255), cv2.FILLED)
            cv2.putText(img, f'{int(vol_per)} %', (40, 450), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)

        # FPS
        c_time = time.time()
        fps = 1 / (c_time - p_time) if (c_time - p_time) > 0 else 0
        p_time = c_time
        cv2.putText(img, f'FPS: {int(fps)}', (20, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Img", img)
        
        # Key Handling
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('t'):
            training_mode = not training_mode
        elif key == ord('s'):
            classifier.train()
        
        # Training Hotkeys
        if training_mode and len(lm_list) != 0:
            if 48 <= key <= 53: # keys 0-5
                recording_label = int(chr(key))
                classifier.log_data(lm_list, recording_label)
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    try:
        run_app()
    except Exception as e:
        print(f"Application crashed: {e}")
