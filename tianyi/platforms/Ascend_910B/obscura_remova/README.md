# Obscura Remova on Ascend 910B

Place a 97-frame, 1280 × 736 video in `outputs/input.mp4`. The first run downloads [Obscura Remova](https://huggingface.co/WepeNerd/Obscura_Remova), [LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) and the [text encoder](https://huggingface.co/Comfy-Org/ltx-2).

```bash
tianyi/platforms/Ascend_910B/obscura_remova/run.sh \
    --video /outputs/input.mp4 \
    --prompt 'Remove the foremost painted stripe from the wall.' \
    --seed 42 --output /outputs/room.mp4
```

Evaluation uses the top half of the [author demo](https://huggingface.co/WepeNerd/Obscura_Remova/blob/907f5d25e0b1d8fcc15936a064fd85b4609e7d2b/examples/1.mp4) as input and measures RGB PSNR against the bottom half. Add `--score-only` to reuse the generated video.

```bash
python3 -m evaluation.obscura_remova_demo.evaluate_ascend910b
```
