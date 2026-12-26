# AWPortraitCN on MetaX C500

[AWPortraitCN](https://huggingface.co/Shakker-Labs/AWPortraitCN/tree/40c43f831e0c8c535b4d2bf798e246c4d2efb9c9) adapts
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
for realistic Chinese portraits. The adapter runs at strength 1.0 and
needs no trigger word.

Inference uses BF16 with model CPU offload, 20 steps, guidance 3.5 and a
256-token limit. The generator uses the [A100 sampling settings](../../../models/shakker_awportrait_cn/config.json).

## Generate a portrait

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/shakker_awportrait_cn/run.sh \
  --prompt 'A studio portrait of an adult in a linen jacket, soft window light' \
  --seed 42 --output /outputs/shakker_awportrait_cn/portrait.png
```

## Evaluate

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts unchanged. One C500 generates a 512 × 512 image for each prompt
with seeds 42 through 141. GenEval scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_awportrait_cn
```
