# HunyuanWorld-1 PanoDiT-Text

Run the text-to-panorama stage on one A100. The default redwood-forest prompt uses seed 42, 1920 × 960 pixels, 50 steps, and guidance 30. The launcher fetches the publisher pipeline under Tencent's community license. Inference downloads the PanoDiT-Text LoRA and FLUX.1-dev components. Hugging Face access to FLUX.1-dev is required. [HunyuanWorld-1 source and license](https://github.com/Tencent-Hunyuan/HunyuanWorld-1.0/tree/57fa9f3a79eae1079c279968cdb9d82c75fa7c86)

```bash
tianyi/models/hunyuanworld_panorama/run.sh
scripts/run_a100.sh a100-cu124-py310 python -m evaluation.hunyuanworld_panorama.evaluate
```

The archived **0.28119879961013794** is the cosine similarity between CLIP ViT-L/14 embeddings of the panorama and the prompt. It measures text alignment on one image.
