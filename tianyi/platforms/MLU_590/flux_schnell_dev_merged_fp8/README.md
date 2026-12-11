# FLUX.1 Schnell–Dev merged FP8 on MLU590

This [FLUX.1 checkpoint](https://huggingface.co/drbaph/FLUX.1-schnell-dev-merged-fp8-4step/tree/c8e85d809dfa7132b4e8ec66ec4dda41a32e3077) bundles the denoiser, text encoders and VAE. The MLU590 runner uses the A100 ComfyUI workflow with 1024 × 1024 images, 28 Euler steps, the simple schedule and CFG 1.

## Inference

Run from the repository root. The runner downloads the pinned checkpoint from Hugging Face and writes the image under `outputs/` by default.

```bash
tianyi/platforms/MLU_590/flux_schnell_dev_merged_fp8/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model flux_schnell_dev_merged_fp8
```

The [GenEval](../../../../evaluation/geneval/README.md) 100-prompt run scored 0.89375 on MLU590 and 0.91875 on A100.
