# Raena Qwen-Image on MLU590

Raena is a LoRA for anime-style images. The MLU runner uses the same Q4_K_M Qwen-Image workflow as A100, with the Lightning LoRA, 1024 × 1408 output, eight Euler steps, `bong_tangent` and CFG 1. Model downloads are pinned in the shared [workflow configuration](../../../models/raena_qwen_image/config.json). [Author's example](https://cdn-uploads.huggingface.co/production/uploads/64b24543eec33e27dc9a6eca/mFduWl-5lO2fBbrzfgNNd.png)

```sh
bash tianyi/platforms/MLU_590/raena_qwen_image/run.sh \
    --prompt 'Anime illustration of a girl in a blue kimono at night' --seed 42 --output /outputs/raena.png
```

The GenEval run uses the first 100 prompts and the same seed sequence as A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model raena_qwen_image
```
