# HunyuanWorld-1 PanoDiT-Text on MetaX C500

PanoDiT-Text generates a 1920 × 960 equirectangular panorama from text.
Both platforms use BF16, 50 steps, guidance 30 and a seeded CPU generator.
The launcher downloads the public panorama adapter and pinned FLUX.1-dev components.
[Panorama adapter](https://huggingface.co/tencent/HunyuanWorld-1/tree/43c47e7c5d7e5c6ac0f8410cb1df31a4af815d88/HunyuanWorld-PanoDiT-Text) ·
[FLUX.1-dev access](https://huggingface.co/black-forest-labs/FLUX.1-dev)

Build the shared C500 image, set `MUXI_RENDER_DEVICE` to the allocated render node,
and set `HF_TOKEN` after accepting the FLUX.1-dev terms on Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/hunyuanworld_panorama/run.sh \
  --prompt 'A forest in the morning mist' --seed 42 --output /outputs/panorama.png
```

The [evaluation](../../../../evaluation/hunyuanworld_panorama/README.md) scores text
alignment for one fixed panorama using CLIP ViT-L/14.

```sh
python3 -m evaluation.hunyuanworld_panorama.evaluate_MUXIC500 --model hunyuanworld_panorama
```
