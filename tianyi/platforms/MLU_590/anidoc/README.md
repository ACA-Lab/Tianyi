# AniDoc on MLU590

[AniDoc](https://github.com/yihao-meng/AniDoc) animates a reference drawing by
tracking matching points in a driving video. It generates 14 frames at 512 × 320
in 25 denoising steps and exports an MP4 at 6 fps.

## Inference

The first run fetches the
[checkpoints](../../../models/anidoc/checkpoints.json) for AniDoc, Stable Video
Diffusion and the tracking models. CoTracker runs on the MLU and selects up to
ten tracks. The CPU handles trajectory selection, grid interpolation and the
CLIP softmax. The denoiser runs on MLU590 with FP16 activations and the same
Euler schedule as A100.

Example inputs · [avatar.png](../../../models/anidoc/avatar.png) · [avatar-line-motion.mp4](../../../models/anidoc/avatar-line-motion.mp4)

```bash
bash tianyi/platforms/MLU_590/anidoc/run.sh \
  --reference /workspace/tianyi/models/anidoc/avatar.png \
  --control /workspace/tianyi/models/anidoc/avatar-line-motion.mp4 \
  --output-dir /outputs/anidoc --seed 42
```

## Evaluation

```bash
python3 evaluation/anidoc_motion/evaluate_MLU590.py --model anidoc
```

This evaluates one published pair, `sample4.png` and `sample4.mp4`, with seed
42. The [motion scorer](../../../../evaluation/anidoc_motion) compares optical
flow directions in adjacent frames. See `outputs/anidoc_motion/motion_direction.json`
for the mean and the score of each valid transition.
