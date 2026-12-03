# FLUX Turbo Alpha LoRA

Apply the Turbo Alpha LoRA to FLUX.1-dev on one A100. The archived settings used FP16 with model CPU offload and FP32 VAE decoding, 1024 × 1024 pixels and 28 steps. Guidance was 3.5 with a CPU generator. [Adapter](https://huggingface.co/alimama-creative/FLUX.1-Turbo-Alpha/tree/7b29bf041b413949089d78b826a5c9726e3c8e50) · [Sampling settings](config.json)

```sh
bash tianyi/models/flux_turbo_alpha/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_turbo_alpha/bench.png
```

GenEval accepted 79/80 single-object images and 16/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.89375**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_turbo_alpha
```
