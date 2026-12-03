# Krea 2 Realism LoRA

Generate 1280 × 1600 images with this realism adapter for Krea 2 Turbo. The A100 run used the original BF16 transformer, eight FlowMatch Euler steps and guidance 0. Moving one transformer block at a time between CPU and GPU kept the VAE on CUDA for full-resolution decoding. Accept the base model’s terms and set `HF_TOKEN` before downloading. [Adapter](https://huggingface.co/gokaygokay/Krea-2-Realism-LoRA/tree/32f0436ac10e985134364e7555898c9f121a46ce) · [Base](https://huggingface.co/krea/Krea-2-Turbo/tree/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7)

```sh
bash tianyi/models/krea_2_realism_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/krea_2_realism_lora/bench.png
```

One A100 generated 100 images using the original GenEval captions. The evaluator accepted 78/80 single-object and 18/20 two-object images for a mean category accuracy of **0.9375**. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model krea_2_realism_lora
```
