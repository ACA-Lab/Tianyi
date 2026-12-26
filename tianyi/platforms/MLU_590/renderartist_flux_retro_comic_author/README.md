# Retro Comic Flux v2 on MLU590

[This LoRA](https://huggingface.co/renderartist/retrocomicflux/tree/46f73222df6c97c9f56c3bef42a11979ba5d5aeb)
gives FLUX.1-dev the look of printed comic panels. The adapter runs at
strength 0.8 with 20 DEIS steps and guidance 3.5 at 512 × 512.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md).
The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. Inference uses BF16.

```bash
bash tianyi/platforms/MLU_590/renderartist_flux_retro_comic_author/run.sh \
    --prompt 'c0m1c, comic book panel, a lighthouse above a stormy sea' --seed 42 --output /outputs/renderartist_flux_retro_comic_author.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses all 553 prompts across six categories
with seeds 42–594. The evaluator sends the prompts without a prefix.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model renderartist_flux_retro_comic_author --full
```
