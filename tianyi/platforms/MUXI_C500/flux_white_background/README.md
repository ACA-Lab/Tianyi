# FLUX White Background LoRA on MetaX C500

This LoRA adapts FLUX.1-dev to place subjects on a white background. C500 reuses the A100 pipeline with FP16 inference and FP32 VAE decoding.
Both platforms generate 1024 × 1024 images with 28 FlowMatch Euler steps, guidance 3.5, a 512-token T5 limit and a CPU random generator.
[Published adapter](https://huggingface.co/gokaygokay/Flux-White-Background-LoRA/tree/15bd85440adb3ef39c6432717646b1d71f1e0d94) · [FLUX.1-dev base checkpoint](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/flux_white_background/run.sh \
  --prompt 'a photo of a bench on a white background' --seed 42 \
  --output /outputs/flux_white_background/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.91875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_white_background
```
