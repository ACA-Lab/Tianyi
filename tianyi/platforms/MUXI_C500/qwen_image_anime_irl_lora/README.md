# Qwen-Image Anime IRL LoRA on MetaX C500

Anime IRL is a LoRA for rendering anime scenes as photographs with Qwen-Image.
The [A100 configuration](../../../models/qwen_image_anime_irl_lora/config.json)
selects BF16 weights, 512 × 512 images, 50 steps and true CFG 4. C500 uses
model CPU offload to run the pipeline on one card.

## Inference

Set `MUXI_RENDER_DEVICE` to the allocated render node. On first use the shared
C500 image downloads [Qwen-Image](https://modelscope.cn/models/Qwen/Qwen-Image/files?Revision=ea93a4238ec8a7781b856025dacd50d18ef51972)
from ModelScope and the [Anime IRL LoRA](https://huggingface.co/flymy-ai/qwen-image-anime-irl-lora/tree/8dcca17f33d54db932aa7f11ab944b500304ce07)
from Hugging Face. The adapter runs at scale 1.

```sh
bash tianyi/platforms/MUXI_C500/qwen_image_anime_irl_lora/run.sh \
  --prompt 'Real life Anime in a cozy kitchen' --seed 42 --output /outputs/qwen_image_anime_irl_lora/kitchen.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
verbatim, a single space as the negative prompt and CPU seeds 42–141.
Both platforms passed 80 of 80 single-object prompts and 19 of 20 two-object
prompts, for a category mean of 0.975.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qwen_image_anime_irl_lora
```
