# ImageDream Diffusers port

[dylanebert/multi-view-diffusion](https://huggingface.co/dylanebert/multi-view-diffusion) generates four 256 × 256 views of a reference image. This entry point uses one A100, 20 denoising steps and guidance 7.

Example input · [object.png](object.png)

```bash
tianyi/models/multi_view_diffusion/run.sh \
  --image /workspace/tianyi/models/multi_view_diffusion/object.png --prompt "A ceramic mug"

python -m evaluation.imagedream_sdxl.evaluate
```

Evaluation downloads the two [published ImageDream SDXL examples](https://huggingface.co/datasets/Peng-Wang/ImageDream), scores each of the four views against its input using CLIP ViT-L/14, and gives both inputs equal weight. The archived external-appearance proxy was **0.8430953845381737** on the two selected examples. The seeds control the initial sampling noise. The upstream VAE samples the input image posterior with the process RNG.
