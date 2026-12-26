# Xinsir Tile SDXL on MLU590

The model generates an image from a caption and a low-resolution reference. The runner resizes the reference to 512 × 512, downscales it to 256 × 256 using BOX resampling and brings it back to 512 × 512 with bicubic interpolation. It then samples a 1024 × 1024 image using 20 Euler steps, guidance 6.5 and control strength 0.8. [ControlNet](https://huggingface.co/xinsir/controlnet-tile-sdxl-1.0/tree/1ae8d9529efe58f7362a987363ff86a7904dc84f) · [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0/files?Revision=3bc892782d6062ef9e880390ee8b2d5d69273f38)

Example input · [bench.jpg](../../../models/xinsir_tile_sdxl/bench.jpg)

```sh
bash tianyi/platforms/MLU_590/xinsir_tile_sdxl/run.sh \
  --image /workspace/tianyi/models/xinsir_tile_sdxl/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

GenEval evaluates 100 prompts conditioned on class-matched COCO val2014 references.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model xinsir_tile_sdxl
```
