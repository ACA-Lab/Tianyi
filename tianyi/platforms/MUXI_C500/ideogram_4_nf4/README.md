# Ideogram 4 NF4 on MetaX C500

Ideogram 4 generates images from text. Both transformers use NF4 weights
and BF16 computation. C500 scales NF4 values and computes masked attention
in FP32 before returning BF16 results.

## Inference

Follow the [C500 setup](../README.md#setup) for one card. Accept the
[Ideogram terms](https://huggingface.co/ideogram-ai/ideogram-4-nf4) and set
`HF_TOKEN` so the first run can download the weights.

For A100 noise rounding, copy the [shared lookup table](../pyramid_flow_sd3/README.md#inference)
to `outputs/a100-trig.npz`. You can reuse this file for all seeds.

```sh
bash tianyi/platforms/MUXI_C500/ideogram_4_nf4/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

The native logit-normal schedule uses 24 steps and guidance 7 for a 512 × 512 image.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts with seeds 42–141. The CPU scorer averages the single-object and
two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ideogram_4_nf4
```
