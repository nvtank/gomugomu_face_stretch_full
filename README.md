# Gum-Gum Face Stretch

**Gum-Gum Face Stretch** is a realtime webcam effect built with Python, OpenCV, and MediaPipe. It detects your face, hand, and pinch gesture, then creates a rubber-like face stretching effect.

Author: **Nguyen Van Tuan Anh**

## Overview

When you pinch your thumb and index finger near your cheek, mouth corner, lip, or chin and drag away, the app will:

- detect face anchor points with MediaPipe Face Mesh;
- detect the thumb-index pinch gesture with MediaPipe Hands;
- deform the local face region around the grabbed point;
- stretch a textured ribbon sampled from the real face image toward the hand;
- snap the effect back when you release the pinch.

The goal is to create an AR/anime-style rubber face stretch effect, closer to a textured face filter than a simple drawn line.

## Features

- Realtime webcam effect.
- Face and hand tracking with MediaPipe.
- Supports cheek, lip, mouth-corner, and chin anchors.
- Textured stretch ribbon sampled from the face.
- Local directional face deformation.
- Landmark smoothing to reduce jitter.
- Spring-like snap-back animation.
- Debug overlay for state, FPS, and pinch distance.
- No custom model training required.
- No GPU required.

## Requirements

Recommended Python version: 3.10 or 3.11.

```bash
pip install -r requirements.txt
```

For NixOS, this repository includes `shell.nix`:

```bash
nix-shell
.venv311/bin/python main.py
```

## Run

Run with the default camera:

```bash
python main.py
```

If the default camera does not work:

```bash
python main.py --camera 1
```

Disable face deformation and keep only the stretch rendering:

```bash
python main.py --no-warp
```

Start without the debug overlay:

```bash
python main.py --no-debug
```

## Controls

| Key | Action |
|---|---|
| `q` / `ESC` | Quit |
| `d` | Toggle debug overlay |
| `m` | Toggle face warp |
| `SPACE` | Toggle mirror camera |
| `s` | Save screenshot |

## How To Use

1. Put your face in front of the webcam.
2. Move your hand near your cheek, mouth corner, lip, or chin.
3. Pinch your thumb and index finger.
4. Drag your hand away to stretch the face region.
5. Release the pinch to snap the effect back.

For a mouth-stretch demo, start the pinch near the left or right mouth corner, then pull sideways.

## Project Structure

```text
.
├── main.py
├── requirements.txt
├── shell.nix
├── README.md
└── src
    ├── app.py
    ├── config.py
    ├── deformer.py
    ├── detectors.py
    ├── gesture.py
    ├── renderer.py
    └── utils.py
```

## Main Files

- `main.py`: parses command-line arguments and starts the app.
- `src/app.py`: manages the camera loop, stretch state, and snap-back state.
- `src/detectors.py`: extracts face and hand landmarks from MediaPipe.
- `src/gesture.py`: detects the thumb-index pinch gesture.
- `src/deformer.py`: deforms the local face region around the grabbed point.
- `src/renderer.py`: renders the textured stretch ribbon.
- `src/config.py`: stores tunable parameters.
- `src/utils.py`: utility functions for distance, smoothing, easing, and FPS.

## Tuning

Open `src/config.py` to adjust:

- `pinch_start_px`: distance threshold for starting a pinch.
- `pinch_release_px`: distance threshold for releasing a pinch.
- `grab_radius_px`: how close the pinch must be to a face anchor.
- `warp_strength`: strength of the face deformation.
- `warp_radius_px`: size of the affected face region.
- `snap_duration_sec`: snap-back duration.
- `stretch_texture_alpha`: visibility of the textured stretch ribbon.
- `stretch_mesh_rows` and `stretch_mesh_cols`: internal mesh detail for the ribbon.

## Notes

MediaPipe or TensorFlow Lite may print startup warnings. They are usually harmless if the webcam window opens and the effect runs normally.
