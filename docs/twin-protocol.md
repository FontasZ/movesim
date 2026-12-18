# Recording protocol for a movement twin

About ten minutes with two phones. The same protocol before and after a class (yoga, Pilates, a
Feldenkrais lesson) gives the before/after comparison; the first recording also builds the
person's twin.

## What you need

- Two phones on tripods (or propped steady), landscape, 1080p, 30 or 60 fps, the same on both.
- A room with about 4 × 4 m clear: the person in the middle, both phones about **3 m** away, at
  waist height (about 1 m), **about 60° apart**, both seeing the person's front side (for example
  front-left and front-right). Each phone must see the whole body, feet and hands included, in
  every movement; a step back is better than a cut-off hand.
- Plain, close-fitting clothes; bare feet or flat shoes. Nothing hanging loose at the hips.
- An A3 or A4 checkerboard (or ChArUco board) printed flat on card, for calibrating the cameras.
- The person's height and weight, as they know them.

## Before the person moves: calibrate the cameras (2 minutes)

1. Start both phones recording; keep them recording until the end.
2. Clap once, sharply, in view of both: the clap lines up the two videos in time.
3. Walk the checkerboard slowly through the space where the person will be, tilting it, at
   several heights, about 30 seconds, so that both phones see it at the same moments.
4. Lay the board flat on the floor in the middle for 5 seconds: it sets where the floor is and
   which way is up.

## The movements (5 minutes)

Each held or repeated as said, slowly, in comfort; nothing to the limit. The twin's body comes
from the first part; the rest show how the person moves.

| # | movement | how | what it gives |
|---|---|---|---|
| 1 | Stand still | 5 s, arms by the sides, feet hip-width, looking ahead | lengths of the bones, height, posture |
| 2 | Arms forward and up | 3 times, both arms together, to overhead and down | arms, shoulders, the upper back's share |
| 3 | Arms out to the sides | 3 times, to shoulder height and down | shoulder width, shoulder blades |
| 4 | Elbows | 3 times, bend fully and straighten, palms up | forearm length |
| 5 | Knees up | 3 times each side, standing, knee toward the chest (hold a chair if needed) | hips and knees |
| 6 | Squat | 5 times, as deep as comfortable, heels down | hips, knees, ankles together; effort |
| 7 | Bend forward | 3 times, hands sliding down the legs, then roll up | the spine rounding, hips |
| 8 | Side bends | 3 times each side, a hand sliding down the outside of the leg | the spine sideways |
| 9 | Turn | 3 times each side, looking behind over the shoulder, feet still | the spine and neck turning |
| 10 | Walk | 4 m across the room and back, at an easy pace | how it all comes together |
| 11 | Stand still | 5 s, as at the start | a check: does the body come out the same? |

## After the class

The same, with the phones where they were (mark the tripod feet with tape) and the checkerboard
again. Same order, same counts, same instructions.

## Then

    # landmarks in each video (MediaPipe, a few seconds per second of video)
    uv run --no-project --python 3.12 --with mediapipe==0.10.18 --with "opencv-python-headless<4.11" \
        python tools/detect_video.py left.mp4 -o left.npz
    # build the twin and follow the movements; compare two sessions
    uv run movesim twin fit --landmarks left.npz right.npz --calibration cams.toml \
        --height 1.72 --mass 64 -o out/twin/maria-before
    uv run movesim twin compare out/twin/maria-before out/twin/maria-after

## Why this way

- **Two phones, 60° apart**: one camera cannot tell depth; with two the points come out in 3D.
  Wider than 90° and the phones stop seeing the same points; narrower than 30° and depth gets
  poor. Four cameras do better (the real-video check in docs/twin-evaluation.md), but two is
  what a studio has.
- **Holds and slow repeats**: the bone lengths come from many frames; fast movement blurs.
- **Standing still at the start and the end**: the trunk and neck lengths only make sense
  upright, and the end check shows how steady the twin is that day.
- **Same protocol before and after**: changes smaller than the session-to-session noise can't
  be told from noise. With two phones that is about 4° for bending forward, 8–9° for the hips,
  10–14° for the knees, 10° for turning the trunk, 15° for bending sideways and 10–20° for the
  arms (docs/twin-evaluation.md).

## Not yet

- Camera calibration from the checkerboard video is not in movesim yet: use OpenCV's
  `calibrateCamera` / `stereoCalibrate` or Pose2Sim's calibration, and pass the result as a
  .toml (Pose2Sim's format) or a Qualisys .qca.txt.
- The clap alignment is by hand for now (trim both videos to start at the clap).
- No floor movements yet (lying, kneeling): the detector and the twin's floor contact are only
  checked standing.
