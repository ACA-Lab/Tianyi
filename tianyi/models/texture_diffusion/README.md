# Texture Diffusion

Generate an image on one A100.

```sh
bash tianyi/models/texture_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/texture_diffusion/bench.png
```

The archived loader used the FP16 Diffusers pipeline with the checkpoint's DDIMScheduler. Its sampling configuration specifies 512 × 512 images, 50 steps, guidance 7.5 and a CPU random generator. [Published model](https://huggingface.co/dream-textures/texture-diffusion/tree/981e240aab8807bbf8b04afdb7f5c3f893c22e43) · [Sampling parameters](config.json)

Run the full 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model texture_diffusion
```

The archived detector scored 70/80 for single objects and 5/20 for two objects. The mean category accuracy is **0.5625**. [GenEval protocol](../../../evaluation/geneval/README.md)
