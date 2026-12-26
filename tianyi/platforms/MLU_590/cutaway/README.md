# CutAway on MLU590

[CutAway](https://huggingface.co/Conflictx/CutAway/tree/7bc177b4c2e33463f8f1bd74d5372b1f3588ef21) is a textual inversion embedding for Stable Diffusion 2.1. Include `CutAway` in the prompt to activate the learned style.

## Inference

Run from the repository root with the shared MLU590 image and [A100 noise tables](../chronoedit_14b/README.md#inference). The first run downloads [Stable Diffusion 2.1](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1) from ModelScope and `CutAway-500.pt` from Hugging Face. The [A100 configuration](../../../models/cutaway/config.json) sets four DDIM steps and guidance 7.5 at 512 × 512 in FP16.

```sh
bash tianyi/platforms/MLU_590/cutaway/run.sh \
    --prompt 'a cross section of a steam locomotive, CutAway, detailed illustration' --seed 42 --output /outputs/cutaway/engine.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses all 553 prompts
with seeds 42–594. The evaluator appends `, CutAway` for generation only.
The MLU scores the images against the original labels.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model cutaway --full
```
