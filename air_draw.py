"""
Air Drawing with Hand Tracking
--------------------------------
Draw on screen by moving your index finger in front of the webcam.

Controls:
  - Raise ONLY your index finger (others folded) -> Draw mode
  - Raise index + middle finger together        -> Move mode (no drawing, like "lifting the pen")
  - Press 'c'  -> Clear canvas
  - Press 'q'  -> Quit
  - Press '1'-'5' -> Change color (Blue, Green, Red, Yellow, Purple)
  - Press '+' / '-' -> Increase / decrease brush size

Requirements:
    pip install opencv-python mediapipe numpy
"""

import cv2
import numpy as np
import mediapipe as mp
import time


class HandTracker:
    def __init__(self, max_hands=1, detection_conf=0.7, tracking_conf=0.7):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.tip_ids = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky tips

    def find_hands(self, frame, draw=True):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(rgb)

        if self.results.multi_hand_landmarks:
            for hand_landmarks in self.results.multi_hand_landmarks:
                if draw:
                    self.mp_draw.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                    )
        return frame

    def find_positions(self, frame, hand_no=0):
        landmark_list = []
        if self.results.multi_hand_landmarks:
            if hand_no < len(self.results.multi_hand_landmarks):
                hand = self.results.multi_hand_landmarks[hand_no]
                h, w, _ = frame.shape
                for idx, lm in enumerate(hand.landmark):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    landmark_list.append([idx, cx, cy])
        return landmark_list

    def fingers_up(self, landmark_list):
        """Returns a list of 5 booleans: [thumb, index, middle, ring, pinky]"""
        fingers = []
        if not landmark_list:
            return [False, False, False, False, False]

        # Thumb (compare x, since thumb moves sideways)
        if landmark_list[self.tip_ids[0]][1] > landmark_list[self.tip_ids[0] - 1][1]:
            fingers.append(True)
        else:
            fingers.append(False)

        # Other 4 fingers (compare y, tip above pip joint means finger is up)
        for tip_id in self.tip_ids[1:]:
            if landmark_list[tip_id][2] < landmark_list[tip_id - 2][2]:
                fingers.append(True)
            else:
                fingers.append(False)

        return fingers


def main():
    cap = cv2.VideoCapture(0)
    cap.set(3, 1280)  # width
    cap.set(4, 720)   # height

    tracker = HandTracker(max_hands=1)

    colors = {
        ord('1'): (255, 0, 0),    # Blue
        ord('2'): (0, 255, 0),    # Green
        ord('3'): (0, 0, 255),    # Red
        ord('4'): (0, 255, 255),  # Yellow
        ord('5'): (255, 0, 255),  # Purple
    }
    draw_color = (255, 0, 0)
    brush_thickness = 8
    eraser_thickness = 50

    canvas = None
    xp, yp = 0, 0  # previous point

    prev_time = 0

    while True:
        success, frame = cap.read()
        if not success:
            print("Could not read from webcam.")
            break

        frame = cv2.flip(frame, 1)  # mirror view

        if canvas is None:
            canvas = np.zeros_like(frame)

        frame = tracker.find_hands(frame, draw=True)
        lm_list = tracker.find_positions(frame)

        if lm_list:
            x1, y1 = lm_list[8][1], lm_list[8][2]   # index fingertip
            fingers = tracker.fingers_up(lm_list)

            index_up = fingers[1]
            middle_up = fingers[2]

            # Move mode: index + middle up -> don't draw, just move pointer
            if index_up and middle_up:
                xp, yp = 0, 0
                cv2.circle(frame, (x1, y1), 15, draw_color, cv2.FILLED)
                cv2.putText(frame, "Move Mode", (x1 - 40, y1 - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Draw mode: only index finger up
            elif index_up and not middle_up:
                cv2.circle(frame, (x1, y1), brush_thickness // 2, draw_color, cv2.FILLED)

                if xp == 0 and yp == 0:
                    xp, yp = x1, y1

                cv2.line(canvas, (xp, yp), (x1, y1), draw_color, brush_thickness)
                xp, yp = x1, y1
            else:
                xp, yp = 0, 0

        # Merge canvas and live frame
        gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray_canvas, 20, 255, cv2.THRESH_BINARY_INV)
        mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        frame = cv2.bitwise_and(frame, mask)
        frame = cv2.bitwise_or(frame, canvas)

        # FPS counter
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time else 0
        prev_time = curr_time
        cv2.putText(frame, f'FPS: {int(fps)}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Color palette UI on top of the frame
        cv2.putText(frame, "1:Blue 2:Green 3:Red 4:Yellow 5:Purple | c:Clear q:Quit +/-:Brush",
                    (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.rectangle(frame, (0, 0), (60, 60), draw_color, cv2.FILLED)

        cv2.imshow("Air Draw - Camera", frame)
        cv2.imshow("Canvas", canvas)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            canvas = np.zeros_like(frame)
        elif key in colors:
            draw_color = colors[key]
        elif key == ord('+') or key == ord('='):
            brush_thickness = min(brush_thickness + 2, 50)
        elif key == ord('-') or key == ord('_'):
            brush_thickness = max(brush_thickness - 2, 2)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
