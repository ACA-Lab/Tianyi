# Xinsir Scribble ControlNet on MetaX C500

[Xinsir Scribble](https://huggingface.co/xinsir/controlnet-scribble-sdxl-1.0)
guides [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
with a prompt and black strokes extracted from a photo. C500 uses the
[A100 preprocessing and sampling settings](../../../models/xinsir_scribble_sdxl/README.md)
for 1024 × 1024 images, FP16 weights, 20 Euler steps, guidance 6.5 and
ControlNet strength 0.8.

## Inference

Export the CPU square-root table once in the A100 environment. Euler uses it
to match the reference noise levels.

```sh
bash scripts/run_a100.sh a100-cu124-py310 python3 \
  -m tianyi.platforms.MUXI_C500.proteus_v0_1.capture_sqrt
```

On C500, [build the shared image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned card. Place the exported
`a100-sqrt.bin` and your photo in `outputs/`. The first run downloads both
models from Hugging Face.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
tianyi/platforms/MUXI_C500/xinsir_scribble_sdxl/run.sh \
  --image /outputs/reference.jpg --prompt "a photo of a bench" \
  --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) downloads the COCO photos
and builds the 100 matching scribbles. Each prompt uses a CPU generator
with seed 42 plus its position in the dataset.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xinsir_scribble_sdxl
```
