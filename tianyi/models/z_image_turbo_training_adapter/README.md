# Z-Image-Turbo training adapter v2

The A100 run generates 512 × 512 images on Z-Image-Turbo in BF16, with 24 steps and guidance 2.5. [Adapter release](https://huggingface.co/ostris/zimage_turbo_training_adapter/tree/654cd1bf8b3589d9442cb1c5e35221879e1af4f3) · [Inference settings](config.json)

```bash
bash tianyi/models/z_image_turbo_training_adapter/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/z_image_turbo_training_adapter/bench.png
```

The 100-prompt evaluation scored 0.94375 on one A100 (M001494-t2i-43). [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model z_image_turbo_training_adapter
```
