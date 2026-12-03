# NAI Anime V2

Generate on one A100 with the [NovelAI UNet and VAE](https://huggingface.co/NovelAI/nai-anime-v2/tree/e8a701f0c9fd2a152bf9c6d2f47b34d1a5acad56) and the archived Stable Diffusion 1.5 text encoder and tokenizer from ModelScope. NovelAI provides the weights for research and personal use under CreativeML Open RAIL-M and CC BY-NC-SA 4.0.

```bash
tianyi/models/nai_anime_v2/run.sh --prompt 'a watercolor painting of a train' --seed 42 --output /outputs/nai_anime_v2/train.png
python -m evaluation.geneval.evaluate --model nai_anime_v2
```

The archived GenEval100 run used 512×512, FP16, 50 DDIM steps, guidance 7.5, and no CLIP skip. The author recommends using the penultimate CLIP layer; the launcher preserves the archived setting so the score refers to the same configuration. The recorded GenEval100 score was **0.56875**.
