# WorldGen panorama on MetaX C500

WorldGen generates a panorama from text using a FLUX.1-dev adapter. C500 and A100
use BF16, 20 steps, guidance 3.5 and 512 × 512 resolution. The runner appends the
author's `WorldGen` trigger to the prompt and downloads the published adapter.
[WorldGen](https://github.com/ZiYang-xie/WorldGen) ·
[Adapter](https://huggingface.co/LeoXie/WorldGen/tree/2e2b2cb4dc3144a65481f0ca26b892584436868c)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/worldgen_panorama/run.sh \
  --prompt 'A small, rustic cabin sits alone in a peaceful, snow-covered forest' \
  --seed 44 --output /outputs/panorama.png
```

The evaluation uses the fixed cabin prompt and scores text alignment with CLIP
ViT-L/14. [GPT-Eval3D evaluation](../../../../evaluation/worldgen_gpteval3d/README.md)

```sh
python3 -m evaluation.worldgen_gpteval3d.evaluate_MUXIC500 --model worldgen_panorama
```
