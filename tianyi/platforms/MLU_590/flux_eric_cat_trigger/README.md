# Eric Cat on MLU590

[Eric Cat](https://huggingface.co/ginipick/flux-lora-eric-cat/tree/c82cfae7839396f698cbb6c9937af3c447b90f62)
is a FLUX.1-dev adapter for illustrations in the Eric Cat style. This [preset](../../../models/flux_eric_cat_trigger/config.json)
adds `eric cat style` to the start of each prompt.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and run from the repository root.
The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. Both platforms use BF16,
28 FlowMatch Euler steps and guidance 3.5 at 1024 × 1024.

```sh
bash tianyi/platforms/MLU_590/flux_eric_cat_trigger/run.sh \
    --prompt 'a cat sleeping on a windowsill' --seed 42 --output /outputs/flux_eric_cat.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.
The model receives the same trigger for every prompt. Scoring uses the original object labels.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_eric_cat_trigger
```
