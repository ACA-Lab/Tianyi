# ChronoEdit 14B Upscaler on Ascend 910B

[ChronoEdit](https://huggingface.co/nvidia/ChronoEdit-14B-Diffusers/tree/26b33e0d056203dc30c733ad02b86ac225eb17d5) uses the [upscaler LoRA](https://huggingface.co/nvidia/ChronoEdit-14B-Diffusers-Upscaler-Lora/tree/80dad01baaa04f227a9222e37b5029656105f42e) at strength 1. It resizes the input to 384 × 256 and saves the last frame at 768 × 512.

```sh
bash tianyi/platforms/Ascend_910B/chronoedit_14b_upscaler/run.sh \
  --image /workspace/docs/examples/castle.jpg \
  --prompt "Sharpen the stone walls and roof tiles." \
  --seed 42 --output /outputs/upscaled.png
```

Evaluate all 50 [ImgEdit](../../../../evaluation/imgedit/) requests.

```sh
python3 -m evaluation.imgedit.evaluate_ascend910b --model chronoedit_14b_upscaler
```
