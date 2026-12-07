# FLUX.1 Dev Dedistilled Mix Tuned FP8 on MLU590

[Dedistilled Mix Tuned FP8](https://huggingface.co/wikeeyang/Flux.1-Dedistilled-Mix-Tuned-fp8/tree/aa921713d364c8e460fbb356601d5e011fea7979) is a FLUX.1 Dev checkpoint for text-to-image generation. ComfyUI stores the transformer in FP8 E4M3FN and computes in BF16. The shared graph generates 768 × 768 images with eight Euler steps, the simple schedule and FLUX guidance 3.5.

## Inference

The runner downloads the pinned checkpoint, text encoders and FLUX VAE from Hugging Face. Accept the FLUX.1-dev model terms and export `HF_TOKEN` to download its VAE. Run the commands from the repository root. The example writes to `outputs/bench.png`.

```bash
tianyi/platforms/MLU_590/flux_dev_dedistilled_mix_fp8/run.sh \
    --prompt 'A photo of a bench.' --seed 42 --output /outputs/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model flux_dev_dedistilled_mix_fp8
```

The 100-prompt GenEval subset scored 0.9125 on MLU590 and 0.8875 on A100.
