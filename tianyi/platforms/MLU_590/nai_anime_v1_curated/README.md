# NAI Anime v1 Curated on MLU590

NovelAI released the UNet and VAE for this anime text-to-image model. Both platforms load those weights in FP16 alongside the Stable Diffusion 1.4 text encoder and tokenizer. The shared configuration uses 50 DDIM steps, guidance 7.5 and `clip_skip=2` to generate 512 × 512 images. [NovelAI checkpoint](https://huggingface.co/NovelAI/nai-anime-v1-curated/tree/83da8a69fbe0df4c44a65b6fd77d21493beb6a09) · [Shared configuration](../../../models/nai_anime_v1_curated/config.json)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the model from Hugging Face and the pinned text components from ModelScope.

```sh
bash tianyi/platforms/MLU_590/nai_anime_v1_curated/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/nai_anime_v1_curated/bench.png
```

## Evaluation

GenEval generates 100 images on MLU590 and scores them on CPU. The archived MLU run scored **0.68125**.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model nai_anime_v1_curated
```
