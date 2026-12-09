# Hand Gesture AR

Real-time hand tracking in Python. Two small projects built with a webcam, OpenCV and MediaPipe:

1. **Gesture detection**: tracks both hands as a skeleton and recognises gestures such as open palm, fist, pointing, peace, thumbs up/down and rock on.
2. **AR ball**: pinch to pick up a virtual ball, throw it, catch it with your other hand, and stretch it bigger or smaller using both hands. The ball has gravity and bounces off the screen edges.

## How it works

Both builds run the same four-step loop on every camera frame:

1. **Capture** a frame with OpenCV.
2. **Detect** the hands with MediaPipe's Hand Landmarker, which returns 21 landmarks per hand (wrist, knuckles, joints, fingertips).
3. **Interpret** the landmarks. A gesture is geometry: a finger is "up" when its tip is higher on screen than its middle joint, and a pinch is when the thumb tip and index tip are close together.
4. **Display** the result by drawing on the frame.

The AR ball adds memory between frames (is the ball being held? how fast is it moving?) and a small physics step: gravity, bounces, and a throw velocity measured from how fast your hand moves just before you let go.

## Setup

Tested on a MacBook with Python 3.12. MediaPipe tends to lag behind the newest Python releases, so use Python 3.10 to 3.12.

```bash
git clone https://github.com/YOUR-USERNAME/hand-gesture-ar.git
cd hand-gesture-ar

python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Download the hand landmark model into the project's root folder:

```bash
curl -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

The first time you run a script, macOS will ask for camera permission. If you denied it by accident, enable it under System Settings → Privacy & Security → Camera.

## Run

Run these from the root folder of the project, so the model file is found:

```bash
python gesture-detection/hand_tracker.py
python ar-ball/hand_ball.py
```

Press `q` in the video window to quit.

## Controls

### Gesture detection

Show a gesture to the camera and its name appears on screen, on the left or right side depending on which hand made it.

| Gesture | Fingers |
|---|---|
| Open palm | all up |
| Fist | all down |
| Pointing | index only |
| Peace | index and middle |
| Thumbs up / down | thumb only, tip above / below the wrist |
| Rock on | index and pinky |

### AR ball

| Action | What to do |
|---|---|
| Spawn a ball | press `w` (pressing it again replaces the ball) |
| Pick up | pinch thumb and index finger on the ball |
| Throw | swing your hand and open your fingers |
| Catch | pinch the moving ball with your other hand |
| Resize | pinch the edge of the ball with both hands, then move your hands apart or together |

## Tweaking

The settings at the top of `ar-ball/hand_ball.py` change how it feels: `GRAVITY`, `BOUNCE`, `PINCH_THRESHOLD`, `GRAB_MARGIN` and `EDGE_BAND`.

## Limitations

- Finger-up detection assumes your hand is roughly upright.
- Tracking can swap or drop a hand when your hands overlap.
- The ball is virtual and drawn on the video. It doesn't detect or pick up real objects.
- Pinch distances are measured in pixels, so the pinch threshold depends a little on how far you sit from the camera.

## Built with

- [OpenCV](https://opencv.org/)
- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)

## About this project

I built this as a learning project to teach myself computer vision with Python. I worked through it step by step with help from Claude (Anthropic), which explained the concepts, helped me debug, and wrote some of the larger pieces of code, such as the ball physics. I wrote and tested the hand tracking, the gesture rules and the pinch detection myself, and adjusted the rest to fit what I wanted.
