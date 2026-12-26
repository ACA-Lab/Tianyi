# FLUX Winslow Homer LoRA on MetaX C500

This LoRA gives FLUX.1-dev the style of Winslow Homer’s paintings. [Adapter](https://huggingface.co/openfree/winslow-homer) · [Base model](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
Inference uses BF16 with model CPU offload, 20 steps, guidance 3.5 and a
256-token limit. Each platform uses its own seeded generator.

## Generate an image

Set `MUXI_RENDER_DEVICE` to the allocated C500 render node and run from the
repository root.

```sh
bash tianyi/platforms/MUXI_C500/openfree_flux_winslow_homer/run.sh \
  --prompt 'A sailboat off a rocky coast, homer' \
  --seed 42 --output /outputs/openfree_flux_winslow_homer/example.png
```

## Evaluate

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts unchanged. One C500 generates a 512 × 512 image for each prompt
with seeds 42 through 141. GenEval scores both sets of images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_winslow_homer
```
