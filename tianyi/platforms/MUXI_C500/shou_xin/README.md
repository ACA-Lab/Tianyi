# Shou Xin on MetaX C500

Shou Xin is a FLUX.1-dev LoRA for text-to-image generation. C500 shares the A100 settings and loader, with BF16, model CPU offload, 512 × 512 output, 20 steps, guidance 3.5, and the adapter's default strength of 1.0. [Shou Xin adapter](https://huggingface.co/Datou1111/shou_xin/tree/5b6bd7c1f0f3dc4beb60cacf2068c4cdb7ed6310) · [FLUX.1-dev weights](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

## Inference

Build the shared C500 image, select a render node, and accept the Hugging Face access terms. Run `hf auth login` on the host or set `HF_TOKEN` to a token that can read the adapter. The inference entry point downloads the base and adapter. [C500 setup](../whitebox_cartoonizer/README.md) · [Model access](https://huggingface.co/Datou1111/shou_xin)

```sh
bash tianyi/platforms/MUXI_C500/shou_xin/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The same 100 GenEval prompts produced mean category accuracies of **0.85625** on C500 and **0.84375** on A100. Both runners use the same seeds and draw the initial latents on their own GPUs. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shou_xin
```
