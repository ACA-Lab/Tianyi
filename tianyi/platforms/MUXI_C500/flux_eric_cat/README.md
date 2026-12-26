# FLUX Eric Cat LoRA on MetaX C500

Eric Cat is a FLUX.1-dev adapter trained to generate images of its cat subject. The runner adds `eric cat style, ` to each prompt and loads the pipeline in BF16. C500 offloads model components to host memory between uses. It generates 1024 × 1024 images in 28 Flow Match Euler steps with guidance 3.5 and a 512-token limit. [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) · [Eric Cat adapter](https://huggingface.co/ginipick/flux-lora-eric-cat/tree/c82cfae7839396f698cbb6c9937af3c447b90f62)

## Inference

Build the [shared C500 image](../README.md#setup) and select a card. The runner downloads the base from ModelScope and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/flux_eric_cat/run.sh \
  --prompt 'A cat sits on a sunny windowsill' --seed 42 --output /outputs/flux_eric_cat/cat.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for each of the first 100 prompts with seeds 42–141. The detector scores the original prompts on C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_eric_cat
```
