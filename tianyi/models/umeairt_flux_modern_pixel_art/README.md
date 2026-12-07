# FLUX Modern Pixel Art LoRA

Apply the Modern Pixel Art LoRA to FLUX.1-dev on one A100. The launcher prepends the author's `umempart` trigger to the prompt. Inference uses FP16 with model CPU offload and FP32 VAE decoding, 1024 × 1024 pixels, 28 steps, guidance 3.5, a 512-token limit and a seeded CPU generator. [Adapter](https://huggingface.co/UmeAiRT/FLUX.1-dev-LoRA-Modern_Pixel_art/tree/1566f08eeeb3c4ca49eb7c13bcf8351c0be86644) · [Sampling settings](config.json)

```sh
bash tianyi/models/umeairt_flux_modern_pixel_art/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/umeairt_flux_modern_pixel_art/bench.png
```

The 100-prompt run with the shared C500 settings scored **0.88125** on A100. GenEval accepted 77 of 80 single-object images and 16 of 20 two-object images. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model umeairt_flux_modern_pixel_art
```
