# FLUX Modern Pixel Art on A100

[Modern Pixel Art](https://huggingface.co/UmeAiRT/FLUX.1-dev-LoRA-Modern_Pixel_art/tree/1566f08eeeb3c4ca49eb7c13bcf8351c0be86644) is a LoRA for drawing pixel art with [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev). The first run downloads the adapter from Hugging Face and the base model from ModelScope.

## Inference

Run from the repository root. The launcher adds the trigger `umempart, ` to the prompt. It moves each component from host memory to the A100 when needed and decodes the image in FP32.

```sh
bash tianyi/models/umeairt_flux_modern_pixel_art/run.sh \
    --prompt 'a fishing boat at sunset' --seed 42 --output /outputs/boat.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141. Both platforms use the [same settings](config.json) for 1024 × 1024 images, 28 FlowMatch Euler steps, guidance 3.5 and a 512-token limit. Scoring uses the original prompts.

```sh
python3 evaluation/geneval/evaluate.py --model umeairt_flux_modern_pixel_art
```
