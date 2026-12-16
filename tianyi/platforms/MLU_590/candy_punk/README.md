# CandyPunk on MLU590

[CandyPunk](https://huggingface.co/Conflictx/CandyPunk/tree/591e3be7dc44b93f92ac228d8dd1197bd319a74f) is a textual inversion embedding for Stable Diffusion 2.1. Include `CandyPunk` in the prompt to activate the learned style.

## Inference

Run from the repository root with the shared MLU590 image and [A100 noise tables](../chronoedit_14b/README.md#inference). The first run downloads [Stable Diffusion 2.1](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1) from ModelScope and `CandyPunk.pt` from Hugging Face. The [A100 configuration](../../../models/candy_punk/config.json) sets four DDIM steps and guidance 7.5 at 512 × 512 in FP16.

```sh
bash tianyi/platforms/MLU_590/candy_punk/run.sh \
    --prompt 'a small castle on a hill, CandyPunk, detailed illustration' --seed 42 --output /outputs/candy_punk/castle.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model candy_punk
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 unchanged prompts with seeds 42–141. None contains `CandyPunk`, so the score measures object generation without activating the style. The CPU detector scored **0.10625** on both platforms (17/80 single-object and 0/20 two-object prompts).
