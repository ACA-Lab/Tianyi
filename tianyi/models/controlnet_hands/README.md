# ControlNet Hands

The checkpoint includes Stable Diffusion and ControlNet. The archived A100 run used FP16, 24 UniPC steps and CFG 7.5. Each request ran on one card. [Checkpoint](https://huggingface.co/vllab/controlnet-hands/tree/a98aae5dbdb92ef5787f70bd633fe19dd28a2be0)

Example input · [synthetic-hand-condition.png](synthetic-hand-condition.png)

The image is a synthetic rendered hand condition.

```bash
bash tianyi/models/controlnet_hands/run.sh \
  --image /workspace/tianyi/models/controlnet_hands/synthetic-hand-condition.png --prompt 'A person holding up a right-hand peace sign'
python3 evaluation/hands_pose100/evaluate.py
```

The evaluation reconstructs the 2026 A100 run's 100 synthetic right-hand peace-sign controls from one 21-point skeleton with seeded rotation, scaling and translation. MediaPipe Hand Landmarker 0.10.21 scores extension of the index, middle, ring and pinky fingers on the largest detected hand. A miss counts as four errors. The archived score was **0.255** (102/400), with 43% detection coverage and 1% exact gesture agreement. The score covers this one gesture family. [MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)
