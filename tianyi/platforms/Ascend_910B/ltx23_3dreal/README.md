# LTX-2.3 3DREAL on Ascend 910B

The runner reads the first 17 frames of a 640 × 320 video. It downloads the [3DREAL LoRA](https://huggingface.co/fal/LTX-2.3-3DREAL-LoRA) and [base weights](../../../models/ltx23_3dreal/config.json).

```sh
bash tianyi/platforms/Ascend_910B/ltx23_3dreal/run.sh --video /outputs/render.mp4 \
  --prompt '3DREAL. Make the scene photorealistic while preserving the camera motion.' \
  --seed 42 --output /outputs/3dreal.mp4
```

The [evaluation](../../../../evaluation/kubric_motion_preservation/) measures motion preservation on 15 [Kubric clips](https://huggingface.co/datasets/MotionCrafterevaluation/GeometryCrafter-benchmark).

```sh
python3 -m evaluation.kubric_motion_preservation.evaluate_ascend910b
```
