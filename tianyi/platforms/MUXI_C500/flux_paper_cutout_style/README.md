# FLUX Paper Cutout Style LoRA on MetaX C500

The [Paper Cutout Style LoRA](https://huggingface.co/Norod78/Flux_1_Dev_LoRA_Paper-Cutout-Style)
gives FLUX.1-dev images a layered paper texture. The BF16
pipeline uses 28 steps, guidance 3.5 and a 512-token limit at 1024 × 1024.

## Inference

Follow the [C500 setup](../README.md#setup). The launcher downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/flux_paper_cutout_style/run.sh \
  --prompt 'a fox in a forest, Paper Cutout Style' --seed 42 --output /outputs/fox.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#flux-paper-cutout-style-on-c500)
appends `, Paper Cutout Style` to the first 100 prompts and uses CPU seeds 42–141.
The overall score averages the single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_paper_cutout_style
```
