# Texture Diffusion on MLU590

[Texture Diffusion](https://huggingface.co/dream-textures/texture-diffusion/tree/981e240aab8807bbf8b04afdb7f5c3f893c22e43)
generates flat surface textures with little shadow or directional lighting.
Start the prompt with `pbr` to request a material.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/texture_diffusion/config.json) sets
512 × 512 output, 50 DDIM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/texture_diffusion/run.sh \
    --prompt 'pbr cobblestone path' \
    --seed 42 --output /outputs/cobblestone.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model texture_diffusion
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
