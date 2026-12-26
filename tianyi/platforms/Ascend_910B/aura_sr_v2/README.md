# AuraSR v2 on Ascend 910B

Save a photo as `outputs/input.jpg`. The first run downloads the [weights](https://huggingface.co/fal/AuraSR-v2).

```bash
bash tianyi/platforms/Ascend_910B/aura_sr_v2/run.sh --image /outputs/input.jpg --output /outputs/upscaled.png
python3 -m evaluation.portrait_sr.evaluate_ascend910b --model aura_sr_v2
```

Evaluation downloads 96 [Wikimedia Commons portraits](../../../../evaluation/commons_portraits/) and measures RGB PSNR after 4× upscaling with overlapping tiles.
