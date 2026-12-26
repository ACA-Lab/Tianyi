# Pony V7 Base on MetaX C500

[Pony V7 Base](https://huggingface.co/purplesmartai/pony-v7-base) generates
images from text. The [ComfyUI workflow](../../../models/pony_v7_base/workflow.json)
loads a separate Qwen Image text encoder and VAE and pads text to 768 tokens.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md#inference).
The runner downloads the three model files from Hugging Face on first use.
It uses ComfyUI 0.18.5 with the A100 workflow. On C500 the transformer rounds
partial projection sums to FP16. The VAE adds the convolution bias before
rounding the result to BF16.

```sh
bash tianyi/platforms/MUXI_C500/pony_v7_base/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one 1024 × 1024
image for each of the first 100 prompts. The sampler uses 50 Euler steps
with the simple schedule, CFG 3.5 and denoise 1.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pony_v7_base
```
