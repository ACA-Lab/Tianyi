# Ideogram 4 Unconditional LoRA

Generation copies the FP8 positive transformer into the negative branch and applies the rank-16 adapter to 211 negative-branch layers. The positive branch supplies the original conditional prediction. Sampling uses the native logit-normal schedule. The published settings use 512 × 512 pixels, 50 steps and guidance 7.5 on one A100. Accept Ideogram’s model terms and set `HF_TOKEN` to download the weights. [Checkpoint](https://huggingface.co/ostris/ideogram_4_unconditional_lora/tree/f56068df89a06d6ab4668cd39f1aab45dcb300b6) · [FP8 base](https://huggingface.co/ideogram-ai/ideogram-4-fp8/tree/ee79a7237b519f1402ceacf952f30c8a31ec5073) · [Inference code](https://github.com/ideogram-oss/ideogram4/tree/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2)

```sh
bash tianyi/models/ideogram_4_unconditional_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ideogram_4_unconditional_lora/bench.png
```

GenEval accepted 38/80 single-object and 4/20 two-object images, yielding **0.3375**. The evaluator uses the first 100 official prompts with seeds 42–141. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model ideogram_4_unconditional_lora
```
