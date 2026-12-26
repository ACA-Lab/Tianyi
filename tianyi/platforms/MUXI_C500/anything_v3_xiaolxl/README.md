# Anything V3.0 from xiaolxl on MetaX C500

Anything V3.0 generates anime-style images from text. This example uses
[Anything-V3.0.ckpt from xiaolxl](https://huggingface.co/xiaolxl/Stable-diffusion-models/blob/04b1404d4c2c891bc9941746a13fb8ac4e19dbbc/Anything-V3.0.ckpt).
The [A100 loader](../../../models/anything_v3_xiaolxl/infer.py) downloads the
checkpoint and SD 1.5 configuration on first use. It runs CLIP and the U-Net
in FP16 and decodes with the checkpoint's own VAE in FP32.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated card. The default settings are
512 × 512, 50 PNDM steps and guidance 7.5.

```sh
bash tianyi/platforms/MUXI_C500/anything_v3_xiaolxl/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The [GenEval benchmark](../../../../evaluation/geneval/README.md) uses the first
100 prompts, CPU seeds 42–141 and an empty negative prompt on both platforms.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anything_v3_xiaolxl
```
