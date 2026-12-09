import time
import math
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# =====================================================
# SETTINGS - safe to tweak
# =====================================================
PINCH_THRESHOLD = 60     # pixels between thumb and index tip that counts as a pinch
GRAB_MARGIN = 30         # extra pixels around the ball where a pinch still grabs it
EDGE_BAND = 45           # how close to the ball's edge a pinch must be to start resizing
START_RADIUS = 60        # radius of a newly spawned ball
MIN_RADIUS = 20          # smallest the ball can get (there is no maximum)
GRAVITY = 1500           # pixels per second, per second
BOUNCE = 0.7             # 1.0 = perfectly bouncy, 0 = no bounce
MAX_SPEED = 4000         # speed cap so a jittery frame can't launch the ball
MAX_GRIP_JUMP = 200      # if the pinch we follow "jumps" farther than this in one frame, it's a different hand

# =====================================================
# HAND TRACKER SETUP
# =====================================================
options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.5,
)
landmarker = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
start_time = time.time()

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# =====================================================
# BALL STATE (the program's "memory" between frames)
# =====================================================
ball_active = False               # no ball until you press W
ball_x, ball_y = 0.0, 0.0         # CENTER of the ball
ball_r = START_RADIUS
vel_x, vel_y = 0.0, 0.0           # velocity in pixels per second

grabbing = False                  # one hand is holding the ball
grab_dx, grab_dy = 0.0, 0.0       # where the ball center sits relative to the fingers
grip_x, grip_y = 0.0, 0.0         # where the holding fingers were last frame
resizing = False                  # two hands are stretching the ball
start_dist = 1.0                  # hand distance when resizing began
start_radius = 1.0                # ball radius when resizing began

last_time = time.time()


# =====================================================
# HELPER FUNCTIONS
# =====================================================
def inside(px, py, cx, cy, r, margin=0):
    """Is the point inside the circle? margin makes the circle bigger."""
    return math.hypot(px - cx, py - cy) < r + margin


def on_edge(px, py, cx, cy, r, band):
    """Is the point close to the circle's outline (inside or outside it)?"""
    return abs(math.hypot(px - cx, py - cy) - r) < band


def draw_ball(frame, cx, cy, r, active):
    """Draw the ball. Drawing needs whole numbers, so everything goes through int()."""
    cx, cy, r = int(cx), int(cy), int(r)
    fill = (0, 255, 120) if active else (255, 140, 0)   # BGR colors

    overlay = frame.copy()
    cv2.circle(overlay, (cx + 10, cy + 10), r, (40, 40, 40), -1)   # shadow
    cv2.circle(overlay, (cx, cy), r, fill, -1)                     # translucent body
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    cv2.circle(frame, (cx, cy), r, (255, 255, 255), 2)             # outline

    # small handles on the edge, showing where to pinch for resizing
    for hx, hy in [(cx - r, cy), (cx + r, cy), (cx, cy - r), (cx, cy + r)]:
        cv2.circle(frame, (hx, hy), 6, (255, 255, 255), -1)


# =====================================================
# MAIN LOOP
# =====================================================
while True:
    # ---------- 1. CAPTURE ----------
    success, frame = cap.read()
    if not success:
        print("Failed to capture frame")
        break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    # time since the last frame, used by the physics
    now = time.time()
    dt = max(now - last_time, 0.001)
    last_time = now

    # ---------- 2. DETECT HANDS ----------
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp_ms = int((now - start_time) * 1000)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    # ---------- 3. COLLECT PINCHES ----------
    # Inside the loop we only COLLECT information. The decisions come after it.
    pinch_points = []

    for hand in result.hand_landmarks:
        # skeleton lines
        for a, b in CONNECTIONS:
            ax, ay = int(hand[a].x * w), int(hand[a].y * h)
            bx, by = int(hand[b].x * w), int(hand[b].y * h)
            cv2.line(frame, (ax, ay), (bx, by), (255, 255, 255), 2)

        # joint dots
        for lm in hand:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 5, (0, 255, 0), -1)

        # thumb tip (4) and index tip (8) in pixels
        thumb_x, thumb_y = int(hand[4].x * w), int(hand[4].y * h)
        index_x, index_y = int(hand[8].x * w), int(hand[8].y * h)

        if math.hypot(index_x - thumb_x, index_y - thumb_y) < PINCH_THRESHOLD:
            pinch_x = (thumb_x + index_x) // 2
            pinch_y = (thumb_y + index_y) // 2
            pinch_points.append((pinch_x, pinch_y))
            cv2.circle(frame, (pinch_x, pinch_y), 10, (0, 0, 255), -1)

    # ---------- 4 and 5. BALL LOGIC (only if a ball exists) ----------
    if ball_active:

        # ----- 4. DECIDE WHAT THE PINCHES MEAN -----
        two_hands = len(pinch_points) == 2

        if two_hands:
            (x1, y1), (x2, y2) = pinch_points
            dist = math.hypot(x2 - x1, y2 - y1)

            # start resizing only if BOTH pinches are on the ball's edge
            if (not resizing
                    and on_edge(x1, y1, ball_x, ball_y, ball_r, EDGE_BAND)
                    and on_edge(x2, y2, ball_x, ball_y, ball_r, EDGE_BAND)):
                resizing = True
                grabbing = False
                start_dist = max(dist, 1.0)
                start_radius = ball_r
                vel_x, vel_y = 0.0, 0.0

        if two_hands and resizing:
            # TWO HANDS ON THE EDGE: the radius changes by the same ratio
            # as the distance between your hands. The center stays put.
            ball_r = max(MIN_RADIUS, start_radius * dist / start_dist)

        elif pinch_points:
            # ONE (or an unrelated second) PINCH: grab, carry and throw
            resizing = False

            if grabbing:
                # Follow the pinch closest to where the grip was last frame.
                px, py = min(pinch_points, key=lambda p: math.hypot(p[0] - grip_x, p[1] - grip_y))
                if math.hypot(px - grip_x, py - grip_y) > MAX_GRIP_JUMP:
                    # The holding hand let go; keep its speed for the throw.
                    grabbing = False
                else:
                    new_x = px + grab_dx
                    new_y = py + grab_dy
                    raw_vx = (new_x - ball_x) / dt
                    raw_vy = (new_y - ball_y) / dt
                    vel_x = 0.5 * vel_x + 0.5 * raw_vx
                    vel_y = 0.5 * vel_y + 0.5 * raw_vy
                    vel_x = max(-MAX_SPEED, min(MAX_SPEED, vel_x))
                    vel_y = max(-MAX_SPEED, min(MAX_SPEED, vel_y))
                    ball_x, ball_y = new_x, new_y
                    grip_x, grip_y = px, py
            else:
                # If two pinches, use the one closest to the ball.
                px, py = min(pinch_points, key=lambda p: math.hypot(p[0] - ball_x, p[1] - ball_y))
                if inside(px, py, ball_x, ball_y, ball_r, GRAB_MARGIN):
                    grabbing = True
                    grab_dx = ball_x - px
                    grab_dy = ball_y - py
                    grip_x, grip_y = px, py
                    vel_x, vel_y = 0.0, 0.0

        else:
            # NO PINCH: let go of everything. The ball keeps its velocity (the throw).
            grabbing = False
            resizing = False

        # ----- 5. PHYSICS (only when nobody is holding the ball) -----
        if not grabbing and not resizing:
            vel_y += GRAVITY * dt
            ball_x += vel_x * dt
            ball_y += vel_y * dt

            # floor
            if ball_y + ball_r > h:
                ball_y = h - ball_r
                vel_y = -vel_y * BOUNCE
                vel_x *= 0.9                 # floor friction
                if abs(vel_y) < 120:         # tiny bounces become a full stop
                    vel_y = 0.0
            # ceiling
            if ball_y - ball_r < 0:
                ball_y = ball_r
                vel_y = -vel_y * BOUNCE
            # left wall
            if ball_x - ball_r < 0:
                ball_x = ball_r
                vel_x = -vel_x * BOUNCE
            # right wall
            if ball_x + ball_r > w:
                ball_x = w - ball_r
                vel_x = -vel_x * BOUNCE

        # ----- 6. DRAW THE BALL -----
        draw_ball(frame, ball_x, ball_y, ball_r, grabbing or resizing)

    else:
        cv2.putText(frame, "Press W to spawn a ball", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # ---------- 7. SHOW THE WINDOW AND READ KEYS ----------
    cv2.imshow("Camera Feed", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif key == ord('w'):
        # spawn a fresh ball (this also replaces any existing one)
        ball_active = True
        ball_x, ball_y = w / 2, h * 0.3
        ball_r = START_RADIUS
        vel_x, vel_y = 0.0, 0.0
        grabbing = False
        resizing = False

cap.release()
cv2.destroyAllWindows()