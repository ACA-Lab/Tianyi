# FLUX Paul Cézanne LoRA on MetaX C500

The [Paul Cézanne LoRA](https://huggingface.co/openfree/paul-cezanne) adds a
painting style to [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev).
The C500 launcher shares the A100 pipeline and downloads both models on first use.
It runs in BF16 with CPU offload.

## Generate an image

Set `MUXI_RENDER_DEVICE` to your allocated render node. Include `Cezanne` in
the prompt to request the style.

```sh
bash tianyi/platforms/MUXI_C500/openfree_flux_paul_cezanne/run.sh \
  --prompt 'A village by the sea with trees and mountains, Cezanne' \
  --seed 42 --output /outputs/openfree_flux_paul_cezanne/example.png
```

## Evaluate

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged, without the style trigger. Each image uses 20 steps at 512 × 512,
guidance 3.5 and a 256-token limit.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_paul_cezanne
```
