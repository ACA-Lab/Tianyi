# MotionPro on MLU590

[MotionPro](https://github.com/HiDream-ai/MotionPro) animates an image using a
motion mask and point trajectories. The launcher downloads the MotionPro and
OpenCLIP weights from Hugging Face. The trajectory JSON contains a
`traj_key_points` list of tracks in pixel `[x, y]` coordinates.

Example inputs · [moving-mug.png](../../../models/motionpro/moving-mug.png) · [moving-mug-mask.png](../../../models/motionpro/moving-mug-mask.png) · [moving-mug-tracks.json](../../../models/motionpro/moving-mug-tracks.json)

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles
bash tianyi/platforms/MLU_590/motionpro/run.sh \
  --image /workspace/tianyi/models/motionpro/moving-mug.png \
  --mask /workspace/tianyi/models/motionpro/moving-mug-mask.png \
  --trajectories /workspace/tianyi/models/motionpro/moving-mug-tracks.json \
  --output-dir /outputs/motionpro
```

```bash
python3 evaluation/mcbench_mdvid/evaluate_MLU590.py --model motionpro
```

The evaluator downloads the 15 MC-Bench cases, renders 16 frames per clip at
8 fps and writes the CoTracker MD-Vid pixel error to `outputs/motionpro/mcbench`.
It uses the same H.264 layout and trajectory queries as the A100 evaluation.
