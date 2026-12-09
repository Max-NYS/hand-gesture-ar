import time
import cv2
import mediapipe as mp
import math
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.5,
)
landmarker = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0) # 0 = default camera
start_time = time.time()

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),         # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         # index finger
    (5, 9), (9, 10), (10, 11), (11, 12),    # middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),  # ring finger
    (13, 17), (17, 18), (18, 19), (19, 20), # pinky
    (0, 17),                                # closes the palm
]

def fingers_up(hand):
    """Returns [thumb, index, middle, ring, pinky] as True/False."""
    fingers = []

    # Thumb: it moves sideways, so comparing y doesn't work.
    # Instead: is the tip (4) farther from the pinky base (17) than the joint (3)?
    tip_dist = math.hypot(hand[4].x - hand[17].x, hand[4].y - hand[17].y)
    joint_dist = math.hypot(hand[3].x - hand[17].x, hand[3].y - hand[17].y)
    fingers.append(tip_dist > joint_dist)

    # Other four fingers: tip higher on screen (smaller y) than the middle joint
    for tip, joint in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        fingers.append(hand[tip].y < hand[joint].y)

    return fingers

while True:
    success, frame = cap.read()
    if not success:
        print("Failed to capture frame")
        break
    frame = cv2.flip(frame, 1) # Flip the frame horizontally

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp_ms = int((time.time() - start_time) * 1000)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    h, w = frame.shape[:2]   # frame height and width in pixels

    for idx, hand in enumerate(result.hand_landmarks):
        label = result.handedness[idx][0].category_name
        for lm in hand:
            
            x = int(lm.x * w)
            y = int(lm.y * h)
            
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
        for i, lm in enumerate(hand):
            x = int(lm.x * w)
            y = int(lm.y * h)
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
            
            cv2.putText(frame, str(i), (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        tip = hand[8]
        joint = hand[6]
        for a, b in CONNECTIONS:
            landmark_a = hand[a]
            landmark_b = hand[b]
            ax = int(landmark_a.x * w)
            ay = int(landmark_a.y * h)
            bx = int(landmark_b.x * w)
            by = int(landmark_b.y * h)
            cv2.line(frame, (ax, ay), (bx, by), (255, 255, 255), 2)

        up = fingers_up(hand)

        gesture = ""
        if all(up):
            gesture = "Open Palm"
        elif not any(up):
            gesture = "Fist"
        elif up[1] and not any(up[2:]):
            gesture = "Pointing"
        elif up[1] and up[2] and not any(up[3:]):
            gesture = "Peace"
        elif up[0] and not any(up[1:]) and hand[4].y < hand[0].y:
            gesture = "Thumbs Up"
        elif up[0] and not any(up[1:]) and hand[4].y > hand[0].y:
            gesture = "Thumbs Down"
        elif up[1] and up[4] and not any(up[2:4]):
            gesture = "Rock On"

        if gesture != "":
            if label == "Right":
                x = 10
            else:
                x = w - 350

            cv2.putText(frame, gesture, (x, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 255), 2)
            pass

    cv2.imshow("Camera Feed", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()