# Namsan Tower LoRA on MetaX C500

The [Namsan Tower LoRA](https://huggingface.co/seawolf2357/ntower) adapts FLUX.1-dev for views of Seoul's Namsan Tower. The [A100 settings](../../../models/ntower/config.json) use BF16 with CPU offload, 20 denoising steps, guidance 3.5 and a maximum sequence length of 256.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the LoRA from Hugging Face and [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

```sh
bash tianyi/platforms/MUXI_C500/ntower/run.sh \
  --prompt "namsan tower over Seoul at dusk" --seed 42 --output /outputs/seoul.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts without adding the trigger phrase. It generates one 512 × 512 image per prompt with device seeds 42–141 and averages the single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ntower
```
