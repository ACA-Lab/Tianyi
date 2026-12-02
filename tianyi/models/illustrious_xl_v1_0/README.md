# Illustrious XL v1.0

Generate one image on an A100.

```sh
bash tianyi/models/illustrious_xl_v1_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/illustrious_xl_v1_0/bench.png
```

The archived run loaded `Illustrious-XL-v1.0.safetensors` in FP16 with the SDXL 1.0 base configuration. It used Euler discrete sampling, 30 steps, guidance 7 and a CUDA generator at 1024 × 1024. [Illustrious checkpoint](https://huggingface.co/Liberata/illustrious-xl-v1.0/tree/9b8fa105b8f6a83f90704e16533debd5026582ec) · [Pinned SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling parameters](config.json)

Generate and score all 100 GenEval prompts.

```sh
python3 evaluation/geneval/evaluate.py --model illustrious_xl_v1_0
```

The archived detector marked 62/80 single-object images and 10/20 two-object images correct. The mean category accuracy is **0.6375**. [GenEval protocol](../../../evaluation/geneval/README.md)
