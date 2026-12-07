# FLUX Modern Pixel Art LoRA on MetaX C500

Modern Pixel Art is a FLUX.1-dev adapter for pixel art. The launcher prepends the author's `umempart` trigger to the prompt. Both platforms use FP16 with model CPU offload, FP32 VAE decoding, 1024 × 1024 images, 28 Flow Match Euler steps, guidance 3.5 and a 512-token limit with a seeded CPU generator. [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) · [Modern Pixel Art adapter](https://huggingface.co/UmeAiRT/FLUX.1-dev-LoRA-Modern_Pixel_art/tree/1566f08eeeb3c4ca49eb7c13bcf8351c0be86644)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/umeairt_flux_modern_pixel_art/run.sh \
  --prompt 'A seaside village at sunset' --seed 42 --output /outputs/umeairt_flux_modern_pixel_art/village.png
```

The paired [GenEval evaluation](../../../../evaluation/geneval/README.md) scored 0.85000 on C500 and 0.88125 on A100 across the same 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model umeairt_flux_modern_pixel_art
```
