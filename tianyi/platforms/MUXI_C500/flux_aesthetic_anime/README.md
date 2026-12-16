# FLUX Aesthetic Anime LoRA on MetaX C500

This rank-16 adapter gives FLUX.1-dev a retro anime illustration style. [Adapter](https://huggingface.co/dataautogpt3/FLUX-AestheticAnime/tree/ba98f43cf0059dc67ce2b1a7e718458bd74b9513) · [Base model](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
Inference uses BF16 with model CPU offload, 20 steps, guidance 3.5 and a
256-token limit. The generator uses the [A100 sampling settings](../../../models/flux_aesthetic_anime/config.json).

## Generate an image

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/flux_aesthetic_anime/run.sh \
  --prompt 'A quiet mountain railway station at dusk, hand-painted anime landscape' \
  --seed 42 --output /outputs/flux_aesthetic_anime/example.png
```

## Evaluate

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts unchanged. One C500 generates a 512 × 512 image for each prompt
with seeds 42 through 141. GenEval scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_aesthetic_anime
```
