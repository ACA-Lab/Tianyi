# ZB-Tech Text-to-Image on MLU590

[ZB-Tech’s LoRA](https://huggingface.co/ZB-Tech/Text-to-Image/tree/7f21e47c14713a2e518cebb03de7601fe89a88f4) adapts SDXL 1.0 for text-to-image generation. The launcher loads `pytorch_lora_weights.safetensors` with the [SDXL base](https://modelscope.cn/models/stabilityai/stable-diffusion-xl-base-1.0) used by the A100 implementation.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) first. The first run downloads SDXL from ModelScope and the adapter from Hugging Face. The [shared settings](../../../models/zb_tech_text_to_image/config.json) use FP16, 50 PNDM steps, guidance 7.5 and an empty negative prompt.

```sh
bash tianyi/platforms/MLU_590/zb_tech_text_to_image/run.sh \
    --prompt 'Astronaut riding a horse' --seed 42 --output /outputs/astronaut.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) generates one 512 × 512 image for each of the first 100 prompts with CPU seeds 42–141. Images and scores are saved in `outputs/zb_tech_text_to_image/geneval100-mlu590/`.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model zb_tech_text_to_image
```
