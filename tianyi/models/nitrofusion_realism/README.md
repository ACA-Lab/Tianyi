# NitroSD-Realism

Generate an image on one A100.

```sh
bash tianyi/models/nitrofusion_realism/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/nitrofusion_realism/bench.png
```

The archived run replaced the SDXL base UNet with `nitrosd-realism_unet.safetensors`. It used one inference step, guidance 0, a CUDA generator and the authors' timestep shift of 250 at 1024 × 1024. Chen et al. publish the Realism weights for noncommercial use. [NitroFusion model card and scheduler](https://huggingface.co/ChenDY/NitroFusion/blob/ce7256bf7c74b3968279921d1267797525c31d28/README.md) · [Base checkpoint](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model nitrofusion_realism
```

The archived detector marked 79/80 single-object and 16/20 two-object images correct. The mean category accuracy is **0.89375**. [GenEval protocol](../../../evaluation/geneval/README.md)
