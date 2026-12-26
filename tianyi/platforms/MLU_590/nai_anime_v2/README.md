# NAI Anime V2 on MLU590

[NAI Anime V2](https://huggingface.co/NovelAI/nai-anime-v2) generates anime illustrations using the Stable Diffusion 1.5 text encoder and tokenizer. The MLU590 runner shares the [checkpoint and sampling settings](../../../models/nai_anime_v2/config.json) with A100. It generates 512 × 512 images in FP16 with 50 DDIM steps and guidance 7.5. Both runners use `clip_skip=1` to select the penultimate CLIP layer as recommended by NovelAI.

## Inference

Both platforms generate the initial noise on CPU. Run from the repository root. The first run downloads the checkpoint from Hugging Face and the text encoder and tokenizer from ModelScope.

```bash
bash tianyi/platforms/MLU_590/nai_anime_v2/run.sh \
    --prompt 'a watercolor painting of a train' --seed 42 \
    --output /outputs/nai_anime_v2/sample.png
```

## GenEval

The [evaluator](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The mean of the single-object and two-object accuracy rates was **0.61250** on MLU590 and **0.61250** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model nai_anime_v2
```
