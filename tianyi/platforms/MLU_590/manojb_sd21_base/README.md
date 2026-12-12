# Manojb Stable Diffusion 2.1 Base on MLU590

This text-to-image model uses the [SD 2.1 Base checkpoint](https://huggingface.co/Manojb/stable-diffusion-2-1-base/blob/0094d483a120f3f33dafbd187ea4aa60d10de75c/v2-1_512-ema-pruned.ckpt), including its text encoder and VAE.
ComfyUI 0.18.5 runs the [A100 workflow](../../../models/manojb_sd21_base/workflow.json) with 50 Euler steps, the normal schedule and denoise 1.0. The UNet runs in FP16 and the VAE decodes in BF16.

## Inference

Run from the repository root. The first run downloads the weights from Hugging Face.
The CPU creates the initial noise from the seed. MLU590 generates a 512 × 512 image with guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/manojb_sd21_base/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/manojb_sd21_base/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and seeds 42–141.
The CPU detector scores the 80 single-object and 20 two-object images separately.
The final score is the mean of the two accuracies. MLU590 scored **0.71875** and A100 scored **0.725**.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model manojb_sd21_base
```

Results are written to `outputs/manojb_sd21_base/geneval100-mlu590/geneval_metrics.json`.
