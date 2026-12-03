# Pixel Art XL

The A100 run applied Pixel Art XL to SDXL Base 1.0 at the default LoRA scale. It used 512 × 512 output, FP16, Euler sampling, 50 steps, guidance 7.5 and a CPU noise generator. [Adapter](https://huggingface.co/nerijs/pixel-art-xl/tree/8bf4a4d9ea283e00a51fafda8e0539f8248ea037)

```sh
bash tianyi/models/pixel_art_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pixel_art_xl/bench.png
python3 evaluation/geneval/evaluate.py --model pixel_art_xl
```

GenEval accepted 16/80 single-object images and 1/20 two-object images. The category mean was **0.125**. [Evaluation](../../../evaluation/geneval)
