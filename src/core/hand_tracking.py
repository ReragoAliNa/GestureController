import cv2
import mediapipe as mp
import time
import math

class HandDetector:
    def __init__(self, mode=False, max_hands=2, complexity=1, detection_con=0.5, track_con=0.5):
        self.mode = mode
        self.max_hands = max_hands
        self.complexity = complexity
        self.detection_con = detection_con
        self.track_con = track_con

        self.mp_hands = mp.solutions.hands
        self.tip_ids = [4, 8, 12, 16, 20]
        try:
            self.hands = self.mp_hands.Hands(self.mode, self.max_hands, self.complexity,
                                             self.detection_con, self.track_con)
            self.mp_draw = mp.solutions.drawing_utils
            print("MediaPipe Hands initialized successfully.")
        except Exception as e:
            print(f"Error initializing MediaPipe Hands: {e}")
            self.hands = None

    def find_hands(self, img, draw=True):
        if self.hands is None:
            return img
        
        try:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            self.results = self.hands.process(img_rgb)

            if self.results.multi_hand_landmarks:
                for hand_lms in self.results.multi_hand_landmarks:
                    if draw:
                        self.mp_draw.draw_landmarks(img, hand_lms, self.mp_hands.HAND_CONNECTIONS)
        except Exception as e:
            print(f"Error in finding hands: {e}")
        
        return img

    def find_position(self, img, hand_no=0, draw=True):
        lm_list = []
        if self.hands is None:
            return lm_list

        if self.results.multi_hand_landmarks:
            try:
                my_hand = self.results.multi_hand_landmarks[hand_no]
                for id, lm in enumerate(my_hand.landmark):
                    h, w, c = img.shape
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lm_list.append([id, cx, cy])
                    if draw:
                        cv2.circle(img, (cx, cy), 7, (255, 0, 255), cv2.FILLED)
            except IndexError:
                pass # Hand number out of range
        return lm_list

    def find_distance(self, p1, p2, img, lm_list, draw=True, r=15, t=3):
        x1, y1 = lm_list[p1][1], lm_list[p1][2]
        x2, y2 = lm_list[p2][1], lm_list[p2][2]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        if draw:
            cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), t)
            cv2.circle(img, (x1, y1), r, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (x2, y2), r, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (cx, cy), r, (0, 0, 255), cv2.FILLED)

        length = math.hypot(x2 - x1, y2 - y1)
        return length, img, [x1, y1, x2, y2, cx, cy]

    def fingers_up(self, lm_list):
        fingers = []
        
        # Thumb (Check X direction relative to IP)
        # Note: This simple logic assumes specific hand orientation (usually Right Hand facing cam)
        # For mirrored Left hand it might be inverted. 
        # But we will rely mostly on the other 4 fingers for stable modes.
        if lm_list[self.tip_ids[0]][1] > lm_list[self.tip_ids[0] - 1][1]:
            fingers.append(1)
        else:
            fingers.append(0)

        # 4 Fingers (Check Y, Tip < PIP means Open because Y is 0 at top)
        for id in range(1, 5):
            if lm_list[self.tip_ids[id]][2] < lm_list[self.tip_ids[id] - 2][2]:
                fingers.append(1)
            else:
                fingers.append(0)
        return fingers

class FaceDetector:
    def __init__(self, min_detection_con=0.5):
        self.min_detection_con = min_detection_con
        self.mp_face = mp.solutions.face_detection
        self.face_detection = self.mp_face.FaceDetection(self.min_detection_con)

    def find_faces(self, img, draw=True):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.face_detection.process(img_rgb)
        bboxs = []
        if self.results.detections:
            for id, detection in enumerate(self.results.detections):
                bboxC = detection.location_data.relative_bounding_box
                ih, iw, ic = img.shape
                bbox = int(bboxC.xmin * iw), int(bboxC.ymin * ih), \
                       int(bboxC.width * iw), int(bboxC.height * ih)
                bboxs.append([id, bbox, detection.score])
                if draw:
                    cv2.rectangle(img, bbox, (255, 0, 255), 2)
                    cv2.putText(img, f'{int(detection.score[0] * 100)}%',
                                (bbox[0], bbox[1] - 20), cv2.FONT_HERSHEY_PLAIN,
                                2, (255, 0, 255), 2)
        return img, bboxs
