# AWPortraitCN2 on MetaX C500

[AWPortraitCN2](https://huggingface.co/Shakker-Labs/AWPortraitCN2) is a portrait LoRA from Shakker Labs for FLUX.1-dev. The C500 runner loads `AWPortraitCN_2.safetensors` on the BF16 base model with CPU offload.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the adapter from Hugging Face.

The [A100 configuration](../../../models/shakker_awportrait_cn2/config.json) uses 20 steps, guidance 3.5 and a sequence limit of 256. It generates one 512 × 512 image per prompt.

```sh
bash tianyi/platforms/MUXI_C500/shakker_awportrait_cn2/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with device seeds 42–141. The CPU detector scores the first 80 single-object prompts and the next 20 two-object prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_awportrait_cn2
```
