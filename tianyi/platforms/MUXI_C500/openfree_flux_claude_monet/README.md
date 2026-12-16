# FLUX Claude Monet LoRA on MetaX C500

The [Claude Monet LoRA](https://huggingface.co/openfree/claude-monet/tree/41ba142d73894bccfb630f863414107205ac6bf7)
adds an impressionist painting style to [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev).
Inference uses BF16 with model CPU offload, 20 steps, guidance 3.5 and a
256-token limit. The generator uses the [A100 sampling settings](../../../models/openfree_flux_claude_monet/config.json).

## Generate a painting

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node. Include the artist's name in a prompt to evoke the style.

```sh
bash tianyi/platforms/MUXI_C500/openfree_flux_claude_monet/run.sh \
  --prompt 'Water lilies on a quiet pond at dawn, claude monet' \
  --seed 42 --output /outputs/openfree_flux_claude_monet/pond.png
```

## Evaluate

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts unchanged. One C500 generates a 512 × 512 image for each prompt
with seeds 42 through 141. GenEval scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_claude_monet
```
