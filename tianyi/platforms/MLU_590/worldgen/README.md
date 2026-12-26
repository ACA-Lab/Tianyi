# WorldGen on MLU590

WorldGen generates 3D environments from text or images. This entry runs its [FLUX.1-dev text-to-scene adapter](https://huggingface.co/LeoXie/WorldGen/tree/2e2b2cb4dc3144a65481f0ca26b892584436868c) to produce a 2D preview. It uses the archived BF16 pipeline with model CPU offload, 20 steps and guidance 3.5 at 512 × 512. Include the `WorldGen` trigger in the prompt.

Generate a preview from the repository root with the shared MLU590 image.

```bash
bash tianyi/platforms/MLU_590/worldgen/run.sh \
  --prompt 'A small, rustic cabin sits alone in a peaceful, snow-covered forest, WorldGen' \
  --seed 44 --output outputs/worldgen/cabin.png
```

The evaluation downloads the GPT-Eval3D tournament prompt and calculates CLIP ViT-L/14 cosine on the single generated PNG. The score measures image-text alignment.

```bash
python3 evaluation/gpteval3d/evaluate_MLU590.py --model worldgen
```
