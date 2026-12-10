# Krea 2 Turbo

Generate 1024 × 1024 images using the original gated Turbo checkpoint, Qwen3-VL-4B-Instruct and the Qwen Image VAE. The native Diffusers pipeline uses a BF16 denoiser and text encoder, an FP32 VAE, eight FlowMatch Euler steps, guidance 0 and model CPU offloading on one A100. Accept the publisher’s model terms and provide `HF_TOKEN` for the download. [Checkpoint](https://huggingface.co/krea/Krea-2-Turbo/tree/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7)

```sh
bash tianyi/models/krea_2_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/krea_2_turbo/bench.png
```

The GenEval archive contains 100 images with CPU seeds 42–141. The official evaluator accepted 79/80 single-object and 19/20 two-object images, giving a mean category accuracy of **0.96875**. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model krea_2_turbo
```
