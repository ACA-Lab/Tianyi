# Bonsai Image Ternary 4B MLX on MetaX C500

[Bonsai Image Ternary 4B](https://huggingface.co/prism-ml/bonsai-image-ternary-4B-mlx-2bit)
generates images from text using a 2-bit Klein transformer and a 4-bit
text encoder. This runner reads the packed MLX checkpoint directly.
It uses MACA kernels for 100 quantized projections per step. The host CPU
runs the text encoder, attention, remaining transformer operations and
tiled VAE decoding.

## Inference

[Build the shared image and select one C500](../README.md#setup) on a host
with AVX-512 BF16 support. The first run downloads the checkpoint from
Hugging Face. The runner uses the [A100 settings](../../../models/bonsai_image_ternary_4b_mlx/README.md)
of four FlowMatch Euler steps at 1024 × 1024 with guidance 1.

```sh
bash tianyi/platforms/MUXI_C500/bonsai_image_ternary_4b_mlx/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bonsai.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts and seeds 42–141. The evaluator scores one image per prompt
on the CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bonsai_image_ternary_4b_mlx
```
