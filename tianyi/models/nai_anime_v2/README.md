# NAI Anime V2

Generate on one A100 with the [NovelAI UNet and VAE](https://huggingface.co/NovelAI/nai-anime-v2/tree/e8a701f0c9fd2a152bf9c6d2f47b34d1a5acad56) and the Stable Diffusion 1.5 text encoder and tokenizer from ModelScope. NovelAI provides the weights for research and personal use under CreativeML Open RAIL-M and CC BY-NC-SA 4.0.

```bash
tianyi/models/nai_anime_v2/run.sh --prompt 'a watercolor painting of a train' --seed 42 --output /outputs/nai_anime_v2/train.png
python -m evaluation.geneval.evaluate --model nai_anime_v2
```

The [model card](https://huggingface.co/NovelAI/nai-anime-v2/blob/e8a701f0c9fd2a152bf9c6d2f47b34d1a5acad56/README.md) specifies the penultimate CLIP layer. Both runners use `clip_skip=1` in Diffusers. The A100 run scored **0.6125** on 100 GenEval prompts with 50 DDIM steps, guidance 7.5, FP16 and 512 × 512 images.
