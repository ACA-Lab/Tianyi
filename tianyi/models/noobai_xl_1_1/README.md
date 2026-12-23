# NoobAI XL 1.1

[NoobAI XL 1.1](https://huggingface.co/Laxhar/noobai-XL-1.1/tree/814a274af2b8097c0828819d561ec74c7d0c6cea)
is an SDXL model for anime illustrations.

## Inference

Run from the repository root on one A100. The launcher downloads the
[model components](config.json) from Hugging Face and loads them in FP16.

```sh
bash tianyi/models/noobai_xl_1_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/noobai_xl_1_1/bench.png
```

Euler a runs for 30 steps at 832 × 1216 with guidance 6. The CPU generates
the initial noise and the noise for each sampling step.

## Evaluation

```sh
python3 evaluation/geneval/evaluate.py --model noobai_xl_1_1
```

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The A100 images passed 69 of 80 single-object prompts
and 9 of 20 two-object prompts, for a mean category accuracy of **0.65625**.
