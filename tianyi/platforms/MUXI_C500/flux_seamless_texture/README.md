# FLUX Seamless Texture LoRA on MetaX C500

This LoRA adapts FLUX.1-dev for seamless texture generation. C500 reuses the A100 pipeline with FP16 inference and FP32 VAE decoding.
Both platforms use 512 × 512 images, 50 FlowMatch Euler steps, guidance 7.5, a 512-token T5 limit and a CPU random generator.
[FLUX.1-dev base checkpoint](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/flux_seamless_texture/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/flux_seamless_texture/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.73125** and A100 scored **0.70625**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_seamless_texture
```
