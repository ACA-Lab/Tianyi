# Qwen-Image Anime IRL LoRA on MLU590

[Anime IRL](https://huggingface.co/flymy-ai/qwen-image-anime-irl-lora) is a text-to-image LoRA for [Qwen-Image](https://modelscope.cn/models/Qwen/Qwen-Image). The launcher downloads the base model from ModelScope and the adapter from Hugging Face.

## Inference

Run from the repository root on one MLU590. The transformer, text encoder and VAE use BF16. The adapter runs at scale 1.0.

```sh
bash tianyi/platforms/MLU_590/qwen_image_anime_irl_lora/run.sh \
    --prompt 'a portrait by a window' --seed 42 --output /outputs/qwen_image_anime_irl_lora/portrait.png
```

## GenEval

The evaluator uses the [A100 configuration](../../../models/qwen_image_anime_irl_lora/config.json) for 100 prompts with seeds 42–141. Each image is 512 × 512 with 50 steps, true CFG 4 and a single space as the negative prompt.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model qwen_image_anime_irl_lora
```

The [GenEval detector](../../../../evaluation/geneval/README.md) runs on CPU. Results go to `outputs/qwen_image_anime_irl_lora/geneval100-mlu590/geneval_metrics.json`.
