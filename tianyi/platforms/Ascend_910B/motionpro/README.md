# MotionPro on Ascend 910B

Animate the mug along the supplied tracks. The runner downloads [MotionPro](https://huggingface.co/HiDream-ai/MotionPro) and [OpenCLIP](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K).

```bash
bash tianyi/platforms/Ascend_910B/motionpro/run.sh \
  --image /workspace/tianyi/models/motionpro/moving-mug.png \
  --mask /workspace/tianyi/models/motionpro/moving-mug-mask.png \
  --trajectories /workspace/tianyi/models/motionpro/moving-mug-tracks.json --output-dir /outputs/motionpro
```

Measure MD-Vid on 15 [MC-Bench scenes](../../../../evaluation/mcbench_mdvid/). The evaluator downloads the inputs and runs CoTracker on CPU.

```bash
python3 -m evaluation.mcbench_mdvid.evaluate_ascend910b
```
