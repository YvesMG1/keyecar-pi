---
title: "Teaching a small car to drive: what DAgger taught me about imitation learning"
date: 2026-11-30
status: draft for Yves to review (written 25 November 2026 from the public keyecar-pi README; updated 5 December with the garage-night story: cleaning step and the two failure clips)
---

<!-- Source text of posts/keyecar-pi.html (HTML written by hand from this file; keep both in sync). In the HTML the GIFs and failure clips are looping muted videos (media/hook.*, the 38 s unseen-layout clip from keyecar-pi runs/video/keyecar-pi_run2_x_short.mp4; media/onboard.*; media/fail1.*, media/fail2.*) and the YouTube video is embedded in "Results"; the images below point at their poster frames. -->

> **TL;DR**
> - A Raspberry Pi 5 RC car drives itself from one camera with a network of about 1M parameters, trained on my driving and my corrections (DAgger).
> - On a track layout it never saw, it drove 2:09 with 0 takeovers.
> - It still fails in two telling ways, and taught me four things about imitation learning.

![The car driving autonomously on an unseen newspaper track, with the onboard camera view](media/hook-poster.jpg)

In this clip the car drives a track layout it has never seen. The [full run](https://www.youtube.com/watch?v=Jv9juVpWOz4) lasts 2 minutes and 9 seconds: it follows 4 left and 7 right route commands, and I don't have to take over once. It runs a network with about 1 million parameters on a Raspberry Pi 5, at about 9 ms per camera frame, all on the CPU.

I build production computer-vision systems for a living. Robots are different: the model's output changes what it sees next. I built this car to feel that loop myself, and it taught me more about imitation learning than any paper I had read.

## The setup

![The car](media/car.jpg)

- A Keyestudio 4WD chassis with a Raspberry Pi 5 and one forward-facing camera
- A PlayStation controller: I drive with it, and I give a route command (forward, left or right)
- A MobileNetV3-Small network that maps the last three camera frames plus the route command to throttle and steering, 20 times per second
- ONNX Runtime on the Pi's CPU. Manual input always overrides the network; the stop button and an ultrasonic sensor act as emergency stops

## The loop

The model turned out to be the easy part. Data was the key, and it runs as a loop:

1. **Drive.** To start, I drive the car myself on different track layouts and in different light, and save every frame with the route command and the human, model and executed commands.
2. **Clean.** Every session becomes a review video, and Claude and I go through it: cut bad frames, fix wrong route labels, accept or reject the session. Nothing enters training without this.
3. **Train** the network on a separate machine and export it to ONNX.
4. **Roll out.** The car drives itself while I hold the controller. This is the expensive part: tidy the room, lay out the track, set up the car, every time.
5. **Take over.** When it drifts, I take over, and those corrections go back to step 2.

Steps 4 and 5 are DAgger. A model trained only on my driving never sees the situations it gets itself into: slightly too wide in a bend, slightly too late into a turn. My corrections are exactly those situations, labelled with what I would do. I also keep the frames just before each takeover, when the model was already drifting.

![What the car sees, with the route command and the executed steering and throttle](media/onboard-poster.jpg)

## Results

I trained four variants. All see the last three frames; they differ in whether they get their own previous command as input, how much of the backbone is trained, and whether steering is predicted as one number or as bins. Offline, on validation drives, with each model's own output fed back in:

| | Standard | No previous command | Backbone fully trained | Steering as bins |
|---|---:|---:|---:|---:|
| Steering error (MAE, range -1 to 1) | 0.112 | 0.117 | 0.115 | **0.100** |
| Whole turns followed | 77% | 84% | 81% | **89%** |
| Corrections from a held-out session, gap closed | 0.44 | 0.47 | 0.42 | 0.46 |

On the car, only the standard model has a recorded run so far: the 2:09 run above, on an unseen layout, with 0 takeovers.

[Full run on YouTube](https://www.youtube.com/watch?v=Jv9juVpWOz4)

## Two ways it fails

<!-- Clips: IMG_0687 1:55–2:10 and IMG_0689 2:15–2:25 (keyecar-pi repo); already cut to 720p MP4 for the garage-night deck. -->

![It doesn't know it has left the track](media/fail1-poster.jpg)

**It doesn't know it has left the track.** Once the newspaper is out of the camera's view, the car has no way to tell it is off the track. It only sees the last 0.1 s and has no sense of where it is.

![It learned to avoid newspaper](media/fail2-poster.jpg)

**It learned to avoid newspaper.** Instead of following the track, it steers away from the paper. Avoiding paper fits most of the training data, so that's the simpler rule it picked up.

## Four things I learned

**1. Offline numbers flatter.** On recorded frames an error can't grow: the next frame is always my frame, not the one the model's mistake would have produced. On the car, a small steering error puts it in a slightly worse spot, which makes the next error bigger. That's why the bins model's 89% is a promising number, not a result. The real test is takeovers per minute on the track, and that's next.

**2. The loss averages.** For small errors, Smooth L1 behaves like squared error, so the model learns the average of what I would do. When turning now and turning a bit later are both fine, the average of the two is neither. Predicting steering as bins avoids this, and it has the lowest offline error. It's the same problem diffusion and flow-matching policies solve for robot arms.

**3. Feeding back the previous command invites copying.** If the model sees its last command, the easiest strategy is to repeat it. This is known as causal confusion ([de Haan et al., 2019](https://arxiv.org/abs/1905.11979)) or the copycat problem ([Wen et al., 2020](https://arxiv.org/abs/2010.14876)). Three of the four models do without that input.

**4. Small data finds shortcuts.** One driver, one room, newspaper tracks: about 12,000 demonstration frames plus 3,000 from corrections. Validation error stops improving after about 10 epochs while training error keeps falling. The second failure above is a shortcut like this, and there may be more: the camera sees a lot of fixed furniture, and a quarter of each input is letterbox padding, so the model may partly steer by the room instead of the track. Cropping to the floor and recording elsewhere would tell.

## What I'd change next

- Compare all four models on the track, counting takeovers per minute
- Keep spatial information instead of averaging the image features over the whole frame
- Look further back than 3 frames (0.1 s), with a small GRU or transformer over time
- Predict a short chunk of future commands instead of one step (action chunking)

Next I'm moving the same loop to a robot arm (SO-101 with LeRobot): demonstrations, corrections, and evaluation on real hardware.

Code, all numbers and how they're measured: [github.com/YvesMG1/keyecar-pi](https://github.com/YvesMG1/keyecar-pi). If you work on robot learning in Zürich, I'd be glad to talk: reach me on [LinkedIn](https://www.linkedin.com/in/yvesgoergen/) or [X](https://x.com/ym_goergen).
