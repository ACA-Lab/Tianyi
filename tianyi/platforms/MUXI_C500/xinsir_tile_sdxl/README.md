# Xinsir Tile ControlNet for SDXL on MetaX C500

Tile ControlNet guides SDXL with a low-resolution version of a reference image.
The [A100 pipeline](../../../models/xinsir_tile_sdxl/) resizes the reference
to 512 × 512, downsamples it to 256 × 256 and enlarges it back to 512 × 512.
It generates a 1024 × 1024 image with 20 Euler steps, guidance 6.5, ControlNet
scale 0.8 and a CPU seed generator. The model runs in FP16 and decodes in FP32.

Use the shared [C500 image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
[Tile ControlNet](https://huggingface.co/xinsir/controlnet-tile-sdxl-1.0/tree/1ae8d9529efe58f7362a987363ff86a7904dc84f)
and [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c).

Example input · [bench.jpg](../../../models/xinsir_tile_sdxl/bench.jpg)

```sh
bash tianyi/platforms/MUXI_C500/xinsir_tile_sdxl/run.sh \
  --image /workspace/tianyi/models/xinsir_tile_sdxl/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

[GenEval100](../../../../evaluation/geneval/README.md) downloads the matching
COCO val2014 photos and scores the 100 generated images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xinsir_tile_sdxl
```
