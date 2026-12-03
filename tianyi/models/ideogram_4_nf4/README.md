# Ideogram 4 NF4

The official pipeline loads both NF4 transformers and samples with BF16 arithmetic and its logit-normal schedule. The published settings use 512 × 512 pixels, 24 steps and guidance 7 on one A100. Accept Ideogram’s model terms and set `HF_TOKEN` to download the weights. [Checkpoint](https://huggingface.co/ideogram-ai/ideogram-4-nf4/tree/f664347839e0a87bc495f5c9483cc0014b8e344e) · [Inference code](https://github.com/ideogram-oss/ideogram4/tree/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2)

```sh
bash tianyi/models/ideogram_4_nf4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ideogram_4_nf4/bench.png
```

GenEval accepted 27/80 single-object and 2/20 two-object images, yielding **0.21875**. The evaluator uses the first 100 official prompts with seeds 42–141. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model ideogram_4_nf4
```
