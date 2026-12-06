# Qwen-Image Anime IRL LoRA on MLU590

Anime IRL is a text-to-image adapter for Qwen-Image. It runs on one MLU590 with a BF16 transformer and text encoder and FP32 VAE decoding. The launcher loads the adapter at scale 1.0 after converting its legacy LoRA keys. [Base model](https://modelscope.cn/models/Qwen/Qwen-Image) · [Adapter](https://huggingface.co/flymy-ai/qwen-image-anime-irl-lora/tree/8dcca17f33d54db932aa7f11ab944b500304ce07)

## Inference

The shared image downloads the pinned base and adapter. The default run generates a 512 × 512 image in 50 steps with true CFG 4.0.

```sh
bash tianyi/platforms/MLU_590/qwen_image_anime_irl_lora/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/qwen_image_anime_irl_lora/bench.png
```

## Evaluation

GenEval generates images for the first 100 prompts on MLU590 and scores them on CPU. The archived run scored **0.975**.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model qwen_image_anime_irl_lora
```
