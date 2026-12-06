# Technically Color Z-Image-Turbo

The A100 run generates 512 × 512 images on Z-Image-Turbo in BF16, with 8 steps and guidance 0.0. [Adapter release](https://huggingface.co/renderartist/Technically-Color-Z-Image-Turbo/tree/193838d6d10d552514d51105fa1c07e4a7bbd7e6) · [Inference settings](config.json)

```bash
bash tianyi/models/z_image_turbo_technically_color/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/z_image_turbo_technically_color/bench.png
```

The 100-prompt evaluation scored 0.875 on one A100 (M001729-t2i-28). [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model z_image_turbo_technically_color
```
