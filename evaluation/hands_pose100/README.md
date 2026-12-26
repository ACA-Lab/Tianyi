# ControlNet Hands Peace Sign Evaluation

The evaluator renders 100 synthetic controls from one 21-point right-hand skeleton with seeded rotation, scaling and translation. It uses the same controls, prompts and seeds on both platforms.

MediaPipe Hand Landmarker 0.10.21 selects the largest detected hand and scores extension of the index, middle, ring and pinky fingers. A missed detection counts as four incorrect states. The evaluation measures one gesture family. [Official hand landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)

```sh
python3 -m evaluation.hands_pose100.evaluate
python3 -m evaluation.hands_pose100.evaluate_MUXIC500
```

For C500, set `MUXI_RENDER_DEVICE`; the shared image renders the controls, generates the images and writes `mediapipe_hand_pose_metrics.json` under `outputs/controlnet_hands/muxic500`. [C500 inference](../../tianyi/platforms/MUXI_C500/controlnet_hands/README.md)
