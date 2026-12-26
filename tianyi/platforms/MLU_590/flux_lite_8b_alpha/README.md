# FLUX.1 Lite 8B Alpha on MLU590

[FLUX.1 Lite 8B Alpha](https://huggingface.co/Freepik/flux.1-lite-8B-alpha/tree/812d376439b6e37b0e6f6dd401b2a98b1effacdb) is Freepik’s 8B text-to-image model. The launcher downloads the Diffusers checkpoint from Hugging Face.

## Inference

One MLU590 holds the text encoders, transformer and VAE. The A100 runner splits them across two GPUs. Both use FP16 denoising and FP32 VAE decoding.

```bash
bash tianyi/platforms/MLU_590/flux_lite_8b_alpha/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_lite_8b_alpha/bench.png
```

## GenEval

The [settings](../../../models/flux_lite_8b_alpha/config.json) match the A100 benchmark at 1024 × 1024 with 28 FlowMatch Euler steps, guidance 3.5 and CPU seeds 42–141. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.70000** on MLU590 and **0.70000** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model flux_lite_8b_alpha
```
