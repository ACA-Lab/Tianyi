# FLUX White Background LoRA

Apply the White Background LoRA to FLUX.1-dev on one A100. The archived settings used FP16 on the GPU with FP32 VAE decoding, 1024 × 1024 pixels, 28 steps and a 512-token T5 limit. Guidance was 3.5 with a CPU generator. [Adapter](https://huggingface.co/gokaygokay/Flux-White-Background-LoRA/tree/15bd85440adb3ef39c6432717646b1d71f1e0d94) · [Sampling settings](config.json)

```sh
bash tianyi/models/flux_white_background/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_white_background/bench.png
```

GenEval accepted 75/80 single-object images and 18/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.91875**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_white_background
```
