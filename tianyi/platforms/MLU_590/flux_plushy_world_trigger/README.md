# Plushy World on MLU590

[Plushy World](https://huggingface.co/alvdansen/plushy-world-flux/tree/1c55f0319860d5ee982c34a79834fc3dc7ac02be)
gives characters soft textures and rounded forms. This [preset](../../../models/flux_plushy_world_trigger/config.json)
adds `3dcndylnd style` to the start of each prompt.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and run from the repository root.
The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. Both platforms use BF16,
20 FlowMatch Euler steps and guidance 3.5 at 512 × 512.

```sh
bash tianyi/platforms/MLU_590/flux_plushy_world_trigger/run.sh \
    --prompt 'a bear reading a book' --seed 42 --output /outputs/flux_plushy_world.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.
The model receives the same trigger for every prompt. Scoring uses the original object labels.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_plushy_world_trigger
```
