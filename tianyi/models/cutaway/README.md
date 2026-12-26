# CutAway

CutAway is a textual inversion embedding for Stable Diffusion 2.1. Include
`CutAway` in the prompt to activate the style. The A100 runs in FP16 at
512 × 512 with four DDIM steps and guidance 7.5.

## Inference

The first run downloads [CutAway-500.pt](https://huggingface.co/Conflictx/CutAway/tree/7bc177b4c2e33463f8f1bd74d5372b1f3588ef21)
and the [base model](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1/files).

```sh
bash tianyi/models/cutaway/run.sh --prompt 'a small castle on a hill, CutAway, detailed illustration' --seed 42 --output /outputs/cutaway/castle.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses all 553 prompts with
seeds 42–594. The evaluator appends `, CutAway` once for generation to
activate the embedding and scores against the original prompt metadata.

```sh
python3 evaluation/geneval/evaluate.py --model cutaway --full
```
