# DucHaiten AIart

DucHaiten AIart is a Stable Diffusion checkpoint for text-to-image generation. Generate a single image on an A100.

```sh
bash tianyi/models/duchaiten_aiart/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/duchaiten_aiart/bench.png
```

The runner loads the author's Diffusers components and bundled VAE in FP16. It uses the author's DPM++ 2S Ancestral Karras sampler and negative prompt, with 20 steps, guidance 7.5 and a GPU random generator at 512 × 512. [Published model](https://huggingface.co/DucHaiten/DucHaitenAIart/tree/6610784a2ca1a19fc06479ce13853e4a7a3f2687) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model duchaiten_aiart
```

The aligned GenEval run scored **0.61875** on A100. [GenEval protocol](../../../evaluation/geneval/README.md)
