# Ideogram 4 Arcane Style LoRA

The Arcane adapter from DeverStyle’s collection adds its rank-32 update to 204 linear layers on the positive branch of the FP8 base. The run passed every GenEval prompt verbatim and used the native logit-normal schedule. The published settings use 512 × 512 pixels, 12 steps and guidance 7 on one A100. Accept Ideogram’s model terms and set `HF_TOKEN` to download the weights. [Checkpoint](https://huggingface.co/DeverStyle/Ideogram-4.0-Loras/tree/54c5d62741ff58faa0a2e6b107c6a71ff272d617) · [FP8 base](https://huggingface.co/ideogram-ai/ideogram-4-fp8/tree/ee79a7237b519f1402ceacf952f30c8a31ec5073) · [Inference code](https://github.com/ideogram-oss/ideogram4/tree/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2)

```sh
bash tianyi/models/ideogram_4_arcane_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ideogram_4_arcane_lora/bench.png
```

GenEval accepted 18/80 single-object and 0/20 two-object images, yielding **0.1125**. The evaluator uses the first 100 official prompts with seeds 42–141. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model ideogram_4_arcane_lora
```
