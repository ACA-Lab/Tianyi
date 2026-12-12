# AniReal on MLU590

[AniReal v1.0](https://huggingface.co/Hosioka/AniReal/tree/b74692c284ae0fb87e68e0100f1dc8eb6b156f1f) is a Stable Diffusion 1.5 text-to-image model.
The [A100 configuration](../../../models/anireal/config.json) pairs the U-Net
and VAE in `AniReal.safetensors` with a separate CLIP text encoder.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images)
from the repository root. The launcher downloads the checkpoint, CLIP and
SD 1.5 configuration from Hugging Face. Inference runs in FP16 on MLU590
with 50 DDIM steps, guidance 7.5 and an empty negative prompt.

```sh
bash tianyi/platforms/MLU_590/anireal/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model anireal
```

[GenEval](../../../../evaluation/geneval/README.md) generates a 512 × 512
image for each of the first 100 prompts. The CPU generator uses seeds 42–141.
The detector scores the 80 single-object and 20 two-object prompts on CPU.
