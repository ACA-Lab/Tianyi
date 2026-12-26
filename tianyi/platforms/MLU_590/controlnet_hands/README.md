# ControlNet Hands on MLU590

[ControlNet Hands](https://huggingface.co/vllab/controlnet-hands/tree/a98aae5dbdb92ef5787f70bd633fe19dd28a2be0) combines Stable Diffusion with a ControlNet that follows a rendered hand skeleton. The prompt describes the person and scene. The first run downloads the checkpoint from Hugging Face.

## Inference

Run from the repository root with a 512 × 512 pose image. The pipeline uses FP16, 24 UniPC steps and guidance 7.5.

Example input · [synthetic-hand-condition.png](../../../models/controlnet_hands/synthetic-hand-condition.png)

```bash
bash tianyi/platforms/MLU_590/controlnet_hands/run.sh \
  --image /workspace/tianyi/models/controlnet_hands/synthetic-hand-condition.png \
  --prompt 'A person holding up a right-hand peace sign' \
  --seed 42 --output /outputs/hand.png
```

## Evaluation

```bash
python3 evaluation/hands_pose100/evaluate_MLU590.py --model controlnet_hands
```

The benchmark renders 100 variations of a right-hand peace sign and generates one image per pose on MLU590, with seeds 42–141. [MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) checks four fingers on the largest detected hand. A missed hand counts as four errors.

Finger-state accuracy was **0.2650** (106/400) on MLU590 and **0.2550** (102/400) on A100. Per-image results are in `outputs/MLU_590/controlnet_hands/hands_pose100/mediapipe_hand_pose_metrics.json`.
