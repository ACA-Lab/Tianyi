# FLUX President PJH LoRA on MetaX C500

The [President PJH LoRA](https://huggingface.co/openfree/president-pjh)
adapts FLUX.1-dev for portraits of Park Chung-hee. The BF16
pipeline uses 28 steps, guidance 3.5 and a 512-token limit at 1024 × 1024.

## Inference

Follow the [C500 setup](../README.md#setup). The launcher downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/openfree_flux_president_pjh/run.sh \
  --prompt 'a portrait in a library president_PJH' --seed 42 --output /outputs/portrait.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#flux-president-pjh-on-c500)
appends ` president_PJH` to the first 100 prompts and uses CPU seeds 42–141. The overall
score averages the single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_president_pjh
```
