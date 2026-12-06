# NAI Anime V2 on MLU590

NAI Anime V2 is NovelAI’s Stable Diffusion model for anime-style illustration. The MLU runner loads the merged checkpoint in FP16 with the Stable Diffusion 1.5 configuration. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Checkpoint](https://huggingface.co/NovelAI/nai-anime-v2/blob/e8a701f0c9fd2a152bf9c6d2f47b34d1a5acad56/nai-anime-v2.ckpt) · [Base configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/nai_anime_v2/sample.png`.

```sh
bash tianyi/platforms/MLU_590/nai_anime_v2/run.sh \
  --prompt 'an illustration of a train crossing a snow-covered valley' --seed 42 --output /outputs/nai_anime_v2/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.56875**, with 67/80 and 6/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model nai_anime_v2
```

Images, detector results and `geneval_metrics.json` go to `outputs/nai_anime_v2/geneval100-mlu590/`.
