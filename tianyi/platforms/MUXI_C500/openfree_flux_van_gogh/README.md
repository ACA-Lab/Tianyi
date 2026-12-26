# FLUX Van Gogh LoRA on MetaX C500

This LoRA gives FLUX.1-dev the swirling brushwork of a Van Gogh painting. [Adapter](https://huggingface.co/openfree/van-gogh) · [Base model](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
Inference uses BF16 with model CPU offload, 20 steps, guidance 3.5 and a
256-token limit. Use `gogh` in a prompt to trigger the style.

## Generate an image

Set `MUXI_RENDER_DEVICE` to the allocated C500 render node and run from the
repository root.

```sh
bash tianyi/platforms/MUXI_C500/openfree_flux_van_gogh/run.sh \
  --prompt 'A windmill beneath a starry sky, gogh' \
  --seed 42 --output /outputs/openfree_flux_van_gogh/example.png
```

## Evaluate

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts unchanged. One C500 generates a 512 × 512 image for each prompt
with device seeds 42 through 141. Initial noise can differ between A100
and C500 for the same seed. GenEval scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_van_gogh
```
