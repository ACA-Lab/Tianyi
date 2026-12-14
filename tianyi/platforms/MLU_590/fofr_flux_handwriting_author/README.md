# Flux Handwriting on MLU590

[Flux Handwriting](https://huggingface.co/fofr/flux-handwriting/tree/2a33e459921f01be1897ae3cdbb601cf1579bc29)
adapts FLUX.1-dev to render handwritten text. This [preset](../../../models/fofr_flux_handwriting_author/config.json)
adds `HWRIT handwriting` to the start of each prompt.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and run from the repository root.
The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. Both platforms use FP16,
20 FlowMatch Euler steps and guidance 3.5 at 512 × 512.

```sh
bash tianyi/platforms/MLU_590/fofr_flux_handwriting_author/run.sh \
    --prompt 'a postcard that says "Hello from Paris"' --seed 42 --output /outputs/fofr_flux_handwriting.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.
The launcher adds the trigger to every prompt. Scoring uses the original object labels.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model fofr_flux_handwriting_author
```
