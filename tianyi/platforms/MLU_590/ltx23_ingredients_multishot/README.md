# LTX 2.3 Ingredients Multishot (M001153)

The shared ComfyUI workflow generates 97 frames at 768 × 512 and 25 fps with audio. MLU uses one offload stream and expands the VAE's repeated variance channel before concatenation.

Place the reference sheet at `outputs/reference.jpg`.

```bash
tianyi/platforms/MLU_590/ltx23_ingredients_multishot/run.sh \
  --image /outputs/reference.jpg --prompt "Cut from the hiker to a wide shot of the valley" \
  --seed 1154 --output /outputs/multishot.mp4
python3 evaluation/ltx_ingredients/evaluate_MLU590.py --model ltx23_ingredients_multishot
```

The archived clip scored **0.042666** on the six-attribute CLIP margin. The largest adjacent-frame RGB change was at frame 83, 33 frames after the requested cut.
