# TryOnLabs Outfit Generator on MLU590

[Outfit Generator](https://huggingface.co/tryonlabs/FLUX.1-dev-LoRA-Outfit-Generator/tree/4572477605219b48c4251b8c9fa0c09b042d69dc)
is a FLUX.1-dev LoRA for clothing images. Describe the garment, fabric, cut and color.
The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face.

## Inference

The [sampling settings](../../../models/tryonlabs_flux_outfit_generator_author/config.json) follow the [author's inference function](https://github.com/tryonlabs/FLUX.1-dev-LoRA-Outfit-Generator/tree/9f62e6e9d65943db52c494bcd73999fa76d98836).
One MLU590 generates a 1024 × 1024 image in FP16 with 40 FlowMatch Euler steps,
guidance 4.5 and LoRA strength 1.0.

```sh
bash tianyi/platforms/MLU_590/tryonlabs_flux_outfit_generator_author/run.sh \
    --prompt 'a navy cotton dress with a pleated skirt' --seed 42 --output /outputs/outfit.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) uses the first 100 prompts and CPU seeds 42–141.
The score averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model tryonlabs_flux_outfit_generator_author
```
