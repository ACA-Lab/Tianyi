# FLUX Paper Cutout Style on MetaX C500

[FLUX Paper Cutout Style](https://huggingface.co/Norod78/Flux_1_Dev_LoRA_Paper-Cutout-Style) is a LoRA for layered paper illustrations. The BF16 pipeline loads the adapter at scale 1.0 and offloads the model to CPU between stages.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the adapter from Hugging Face.

The [A100 settings](../../../models/flux_paper_cutout_style/config.json) produce a 512 × 512 image in 20 steps with guidance 3.5 and a maximum sequence length of 256.

```sh
bash tianyi/platforms/MUXI_C500/flux_paper_cutout_style/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 unmodified prompts without a style trigger. The CPU detector scores both object categories and the final result gives each category equal weight.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_paper_cutout_style
```
