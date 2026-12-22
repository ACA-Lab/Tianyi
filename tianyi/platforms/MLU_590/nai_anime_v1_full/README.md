# NAI Anime v1 Full on MLU590

[NAI Anime v1 Full](https://huggingface.co/NovelAI/nai-anime-v1-full) generates anime illustrations using the Stable Diffusion 1.4 text encoder and tokenizer. The MLU590 runner shares the [checkpoint and sampling settings](../../../models/nai_anime_v1_full/config.json) with A100. It generates 512 × 512 images in FP16 with 20 DDIM steps and guidance 7.5. Both runners use `clip_skip=2` to match the archived A100 run.

## Inference

To reproduce the A100 initial noise, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host. Run from the repository root. The first run downloads the checkpoint from Hugging Face and the text encoder and tokenizer from ModelScope.

```bash
bash tianyi/platforms/MLU_590/nai_anime_v1_full/run.sh \
    --prompt 'a small bookshop on a rainy evening' --seed 42 \
    --output /outputs/nai_anime_v1_full/sample.png
```

## GenEval

The [evaluator](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The mean of the single-object and two-object accuracy rates was **0.66250** on MLU590 and **0.68750** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model nai_anime_v1_full
```
