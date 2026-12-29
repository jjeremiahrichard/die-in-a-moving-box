# Die in a moving box

A spinning die hit the walls of a moving box **54 times in 12 seconds**. The recovered Python simulation matches all 361 frames of my recorded run, including the impact counts.

## Recorded run

<video controls muted playsinline src="https://jjeremiahrichard.github.io/-Engineering-Portfolio/assets/die.mp4">
  <a href="https://jjeremiahrichard.github.io/-Engineering-Portfolio/assets/die.mp4">Play the 12-second recording</a>
</video>

[Watch the recorded simulation](https://jjeremiahrichard.github.io/-Engineering-Portfolio/projects/die/)

## Which version should I run?

|Implementation|Impacts in 12 seconds|Purpose|
|---|---:|---|
|[Recorded configuration](replay.py)|54|Reconstructs the animation above. Start here.|
|[Original Python script](original/dice_in_box.py)|328|Uses a smaller box and a much lighter die under gravity.|
|[Original Jupyter notebook](original/dice_in_box.ipynb)|69|Starts from rest with no in-plane gravity and a different shaking motion.|

All three counts were reproduced. Each implementation includes its own dynamics, contact detection, impact response and visualization. The counts depend on the physical setup and initial state.

## Finding the instant of impact

I modeled planar motion with RK4 and tested all 16 die corner and wall pairs in the box frame. Applying an impulse at the end of a step can leave the die inside a wall. I bisect the crossing, apply an elastic normal impulse at contact and integrate the rest of the step. This idealization omits friction and deformation.

## Reproduce the run

With Python 3.14.4 in a fresh environment, run

```sh
python -m pip install -r requirements.txt
python replay.py
```

Open `animation.html` offline and inspect `motion.png` for the two angular trajectories. First impact occurred at 0.326579322 s. The largest contact gap was 5.986e-12 m. Playback uses 30 fps with 32 integration steps per frame.

For the later small-box experiment, run `python original/dice_in_box.py`. To explore the zero-gravity experiment, open `original/dice_in_box.ipynb` with a Jupyter kernel that has the same dependencies and run the cells in order.

## Recorded configuration

|Body|Mass (kg)|Size (m)|Initial x, y, angle (m, m, rad)|Initial vx, vy, spin (m/s, m/s, rad/s)|
|---|---|---|---|---|
|Box|1.60|1.82 × 1.32 interior|0, 0, 0|0, 0, 0|
|Die|0.20|0.36 square|−0.30, 0.20, 0.34|1.10, 0.25, 1.60|

Gravity is 9.81 m/s² downward. The box tracks (0.34 sin 4t, 0.22 sin 7t, 0.24 sin 3.3t) with proportional and damping gains 65 and 7.

## Validation

I checked the reconstruction against the saved animation frame by frame. With a local copy of the original reference, run `python verify_frames.py /path/to/reference/animation.html` from this directory. The comparison checks frame data, including both bodies’ coordinates and the running count. It does not compare browser pixels.

This version recovers my Northwestern ME314 final project from an earlier solver revision and dimensions measured in the first recorded frame. Both files in `original/` are unchanged copies of the original project files.

## Citations

Refer to [citations.txt](citations.txt).
