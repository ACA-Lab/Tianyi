# Texture Diffusion

Texture Diffusion generates material textures from text prompts. The runner encodes text on the CPU in FP16 and generates the image on an A100.

```sh
bash tianyi/models/texture_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/texture_diffusion/bench.png
```

The FP16 pipeline uses 512 × 512 images, 50 DDIM steps, guidance 7.5 and a CPU random generator. [Published model](https://huggingface.co/dream-textures/texture-diffusion/tree/981e240aab8807bbf8b04afdb7f5c3f893c22e43) · [Sampling parameters](config.json)

Run the full 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model texture_diffusion
```

The aligned 100-prompt GenEval run scored **0.5625** on both A100 and C500. [GenEval protocol](../../../evaluation/geneval/README.md)
