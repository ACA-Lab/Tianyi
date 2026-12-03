# FLUX Modern Pixel Art LoRA

Apply the Modern Pixel Art LoRA to FLUX.1-dev on one A100. The archived settings used FP16 with model CPU offload and FP32 VAE decoding, 1024 × 1024 pixels and 28 steps. Guidance was 3.5 with a CPU generator. [Adapter](https://huggingface.co/UmeAiRT/FLUX.1-dev-LoRA-Modern_Pixel_art/tree/1566f08eeeb3c4ca49eb7c13bcf8351c0be86644) · [Sampling settings](config.json)

```sh
bash tianyi/models/umeairt_flux_modern_pixel_art/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/umeairt_flux_modern_pixel_art/bench.png
```

GenEval accepted 78/80 single-object images and 18/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.9375**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model umeairt_flux_modern_pixel_art
```
