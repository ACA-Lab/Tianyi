# Xinsir Scribble ControlNet on MetaX C500

[Xinsir Scribble](https://huggingface.co/xinsir/controlnet-scribble-sdxl-1.0)
guides [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
with a prompt and black strokes extracted from a photo. C500 uses the
[A100 preprocessing and sampling settings](../../../models/xinsir_scribble_sdxl/README.md)
for 1024 × 1024 images, FP16 weights, 20 Euler steps, guidance 6.5 and
ControlNet strength 0.8.

## Inference

[Build the shared C500 image and select a card](../README.md#setup).
The first run downloads both models from Hugging Face.

Example input · [bench.jpg](../../../models/xinsir_scribble_sdxl/bench.jpg)

```sh
tianyi/platforms/MUXI_C500/xinsir_scribble_sdxl/run.sh \
  --image /workspace/tianyi/models/xinsir_scribble_sdxl/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) downloads the COCO photos
and builds the 100 matching scribbles. Each prompt uses a CPU generator
with seed 42 plus its position in the dataset.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xinsir_scribble_sdxl
```
