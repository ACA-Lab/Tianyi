# Midjourney v4 PaintArt on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/ShadoWxShinigamI/Midjourney-v4-PaintArt) and [A100 settings](../../../models/midjourney_paintart/config.json).

```bash
bash tianyi/platforms/Ascend_910B/midjourney_paintart/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/midjourney_paintart/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model midjourney_paintart
```
