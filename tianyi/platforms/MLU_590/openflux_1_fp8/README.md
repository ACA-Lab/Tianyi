# OpenFLUX.1 FP8 on MLU590

[OpenFLUX.1](https://huggingface.co/ostris/OpenFLUX.1/tree/fb984a0999ba79021827357f178f82062bc7a436) is a FLUX.1 Schnell fine-tune that restores standard classifier-free guidance. The MLU590 launcher uses the same ComfyUI workflow as A100, with 1024 × 1024 images, 28 Euler steps, the simple schedule and CFG 3.5.

## Inference

Run from the repository root. The checkpoint and text encoders come from Hugging Face, and the verified FLUX VAE comes from ModelScope.

```bash
tianyi/platforms/MLU_590/openflux_1_fp8/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model openflux_1_fp8
```

The 100-prompt GenEval run scored 0.9125 on MLU590 and 0.91875 on A100.
