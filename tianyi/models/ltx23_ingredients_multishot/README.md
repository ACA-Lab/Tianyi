# LTX 2.3 IC-LoRA Ingredients Multishot

Generate a multishot video with audio using a reference sheet and a shot
description. The model runs on one A100 in the shared CUDA 12.4 image.

Example input · [reference.jpg](reference.jpg)

```bash
bash tianyi/models/ltx23_ingredients_multishot/run.sh \
    --image /workspace/tianyi/models/ltx23_ingredients_multishot/reference.jpg \
    --prompt "A close-up of a brown bear holding a fish, then cut to a wide shot of the river." \
    --seed 1154 --output /outputs/multishot.mp4
```

Put the reference sheet in the repository's `outputs/` directory.

```bash
python3 -m evaluation.ltx_ingredients.evaluate --variant multishot
```

The evaluation uses Lightricks' six-panel reference sheet with the two-shot
prompt from the archived run. It measures the mean CLIP margin across six
attribute pairs on 13 sampled frames. The archived score is
**0.042011251052220665**. It also reports the largest adjacent-frame RGB
change as a cut-timing estimate. The archived peak was 33 frames after the
requested cut.
