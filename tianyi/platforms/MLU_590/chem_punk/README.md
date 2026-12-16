# ChemPunk on MLU590

[ChemPunk](https://huggingface.co/Conflictx/Chempunk/tree/55a685530db700b13eb979cea68dda32a6e82cb6) is a textual inversion embedding for Stable Diffusion 2.1. Include `ChemPunk` in the prompt to activate the learned style.

## Inference

Run from the repository root with the shared MLU590 image and [A100 noise tables](../chronoedit_14b/README.md#inference). The first run downloads [Stable Diffusion 2.1](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1) from ModelScope and `ChemPunk-96.pt` from Hugging Face. The [A100 configuration](../../../models/chem_punk/config.json) sets four DDIM steps and guidance 7.5 at 512 × 512 in FP16.

```sh
bash tianyi/platforms/MLU_590/chem_punk/run.sh \
    --prompt 'a laboratory lit by glowing green glass tubes, ChemPunk, detailed illustration' --seed 42 --output /outputs/chem_punk/lab.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model chem_punk
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 unchanged prompts with seeds 42–141. None contains `ChemPunk`, so the score measures object generation without activating the style. The CPU detector scored **0.10625** on both platforms (17/80 single-object and 0/20 two-object prompts).
