# Papercut SDXL on MLU590

[Papercut](https://huggingface.co/TheLastBen/Papercut_SDXL/tree/b001f28d3913bc1e4a19f2564fa41e39049bec1c)
is a LoRA for layered paper-cut illustrations. The first run downloads the
adapter and [SDXL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c)
from Hugging Face. Both launchers use the [same VAE and sampling settings](../../../models/papercut_sdxl/config.json).

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images)
and run from the repository root. Start the prompt with `papercut` for the
style shown on the model card.

```sh
bash tianyi/platforms/MLU_590/papercut_sdxl/run.sh \
  --prompt 'papercut a lighthouse above the waves' --seed 42 --output /outputs/papercut.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged and CPU seeds 42–141. Each image uses 50 Euler steps at 512 × 512
with guidance 7.5. Both platforms omit the negative prompt so SDXL uses zero
embeddings for the unconditional input.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model papercut_sdxl
```
