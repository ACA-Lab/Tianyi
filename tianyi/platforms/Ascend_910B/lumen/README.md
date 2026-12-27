# Lumen on Ascend 910B

Relight a clip with [Lumen](https://huggingface.co/Kunbyte/Lumen) and the [Wan2.1 components](https://huggingface.co/alibaba-pai/Wan2.1-Fun-1.3B-Control). The output shows the source on the left and the relit video on the right.

```sh
bash tianyi/platforms/Ascend_910B/lumen/run.sh \
  --video /workspace/tianyi/models/lumen/mug-motion.mp4 --mask /workspace/tianyi/models/lumen/mug-motion-mask.mp4 \
  --prompt '柔和的日光照亮桌上的杯子' --output /outputs/relit.mp4
```

The [foreground SSIM evaluation](../../../../evaluation/lumen_relighting/) downloads the author's clip `1217498` and mask and scores 49 frames.

```sh
python3 -m evaluation.lumen_relighting.evaluate_ascend910b
```
