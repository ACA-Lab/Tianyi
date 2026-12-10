# PixelDiT-1300M-1024px on MLU590

[NVIDIA PixelDiT](https://huggingface.co/nvidia/PixelDiT-1300M-1024px/tree/7c63b99a7a399918a1d6478b095698a65f664847) denoises RGB pixels directly and uses Gemma 2 for text conditioning. The MLU590 entry uses the same BF16 checkpoint, Gemma encoder and native flow DPM solver as A100. It generates 1024 × 1024 images in 50 steps with guidance 2.75.

## Inference

```sh
bash tianyi/platforms/MLU_590/pixeldit_1300m_1024/run.sh --prompt 'A photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model pixeldit_1300m_1024
```

GenEval generates one image for each of the first 100 prompts using the same sampling settings.
