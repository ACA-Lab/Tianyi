# FFusion XL DreamShaper LoRA on MLU590

This example pairs the [DreamShaper XL LoRA](https://huggingface.co/FFusion/400GB-LoraXL/tree/160b7ed14a92c995b5145c669b21d40d1c9b0b1f)
with the [FFXL400 v1.1 checkpoint](https://huggingface.co/FFusion/FFXL400/tree/61df200bd2afb2a87a049b98f98584e9a02410b5).
The [A100 loader](../../../models/ffusion_xl_dreamshaper_lora/infer.py) selects
`FF.73.dreamshaperXL10_alpha2Xl10.lora.safetensors` at scale 0.8.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The launcher downloads the weights from Hugging Face and generates a
768 × 768 image with 20 Euler steps and guidance 5.

```sh
bash tianyi/platforms/MLU_590/ffusion_xl_dreamshaper_lora/run.sh \
  --prompt 'a stone bridge over a stream' --seed 42 --output /outputs/dreamshaper.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.
The [sampling settings](../../../models/ffusion_xl_dreamshaper_lora/config.json)
include the same negative prompt for every image.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ffusion_xl_dreamshaper_lora
```
