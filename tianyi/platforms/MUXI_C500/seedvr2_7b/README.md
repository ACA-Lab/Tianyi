# SeedVR2 7B on MetaX C500

[SeedVR2 7B](https://huggingface.co/ByteDance-Seed/SeedVR2-7B) restores video
at four times the input resolution. This runner uses the standard checkpoint,
one diffusion step and guidance 1. It reuses the [A100 windowing code](../../../models/seedvr2_7b/infer.py)
and computes the video and text modulation on CPU with BF16 rounding between operations.

## Inference

Build the [shared image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the assigned card. The image includes the
[author’s code and text embeddings](https://github.com/ByteDance-Seed/SeedVR).
The first run downloads the transformer and VAE from Hugging Face.

The runner reads five frames at a time and keeps the first prediction for
each overlapping frame.

Example input · [road-frames](../../../models/seedvr2_7b/road-frames/)

```sh
bash tianyi/platforms/MUXI_C500/seedvr2_7b/run.sh \
  --frames /workspace/tianyi/models/seedvr2_7b/road-frames \
  --output-dir /outputs/restored --seed 42
```

## Evaluation

The [REDS evaluator](../../../../evaluation/reds_seedvr/README.md) downloads
validation sequence 027, restores all 100 frames and reports mean RGB PSNR
and SSIM against the full-resolution references.

```sh
python3 -m evaluation.reds_seedvr.evaluate_MUXIC500 --model seedvr2_7b
```
