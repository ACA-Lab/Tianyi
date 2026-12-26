# Wan2.2 Sprite Animation on MLU590

This Wan2.2 image-to-video workflow animates a character sprite. It loads the author's high- and low-noise Sprite Animation LoRAs and the LightX2V four-step adapters. The launcher downloads the pinned checkpoints from Hugging Face and uses the same 640 × 640, 25-frame workflow as the A100 entry.

## Inference

Example input · [avatar-sprite.png](../../../models/wan22_sprite_animation/avatar-sprite.png)

```bash
bash tianyi/platforms/MLU_590/wan22_sprite_animation/run.sh \
  --image /workspace/tianyi/models/wan22_sprite_animation/avatar-sprite.png \
  --prompt 'A sprite performs a looping animation.' \
  --seed 42 --output /outputs/sprite.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan22_sprite_animation
```

The evaluator generates 15 clips at 16 fps and reports the ten-dimensional VBench I2V mean.
