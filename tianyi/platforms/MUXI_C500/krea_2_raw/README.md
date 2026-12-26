# Krea 2 Raw on MetaX C500

Krea 2 Raw is the undistilled text-to-image checkpoint that Krea provides
for fine-tuning. This example uses the [original weights](https://huggingface.co/krea/Krea-2-Raw/tree/6b0ece7fffb640c5e3bcbe0a7f10f66b8e60a603),
the Qwen3-VL text encoder and the Qwen Image VAE in BF16. Model CPU
offload moves one component at a time onto a single C500.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` for the allocated card.
Accept the model terms on Hugging Face and set `HF_TOKEN` for the first
download. From the repository root, generate a 1024 × 1024 image in 52
FlowMatch Euler steps with guidance 3.5 and an empty negative prompt.

```sh
bash tianyi/platforms/MUXI_C500/krea_2_raw/run.sh \
  --prompt 'a fox walking in the snow' --seed 42 --output /outputs/krea-raw.png
```

## Evaluation

The [GenEval protocol](../../../../evaluation/geneval/MUXI_C500.md#krea-2-raw-on-c500)
uses the first 100 prompts and CPU seeds 42–141. Both devices use the same
BF16 settings for this comparison.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea_2_raw
```
