# Stable Diffusion 3.5 Medium Turbo on MetaX C500

TensorArt's Stable Diffusion 3.5 Medium Turbo generates images from text. The
C500 runner downloads the same FP16 pipeline as A100 and generates 1024 × 1024
images with 28 FlowMatch Euler steps, shift 3, and guidance 4.5.
[Model weights](https://huggingface.co/tensorart/stable-diffusion-3.5-medium-turbo/tree/e89195b004b3fb37c1ca7c6be91ff0114b7ccf38)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md).

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
bash tianyi/platforms/MUXI_C500/sd_3_5_medium_turbo/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd_3_5_medium_turbo
```

On the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md),
the archived C500 and A100 outputs scored **0.9375** and **0.91875** with the
same scorer.
