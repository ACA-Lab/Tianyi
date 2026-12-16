# FLUX Vintage Ads LoRA on MetaX C500

This adapter gives FLUX.1-dev the look of vintage print advertisements. Start your prompt with `a vintage ad of` to evoke this style. [Adapter](https://huggingface.co/multimodalart/vintage-ads-flux/tree/ec5e2dbc1ff3b5a60ade6fb7ef3e56c6f3801e0d) · [Base model](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
Inference uses BF16 with model CPU offload, 20 steps, guidance 3.5 and a
256-token limit. The generator uses the [A100 sampling settings](../../../models/multimodalart_flux_vintage_ads/config.json).

## Generate an image

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/multimodalart_flux_vintage_ads/run.sh \
  --prompt 'a vintage ad of a bright red bicycle outside a seaside cafe' \
  --seed 42 --output /outputs/multimodalart_flux_vintage_ads/example.png
```

## Evaluate

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts unchanged. One C500 generates a 512 × 512 image for each prompt
with seeds 42 through 141. GenEval scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model multimodalart_flux_vintage_ads
```
