# ReV Animated v1.2.2 on MLU590

[ReV Animated](https://huggingface.co/s6yx/ReV_Animated/tree/e77d9937e1d3772579eb9f94f415f2a69b517e49)
is a merged Stable Diffusion 1.5 model for stylized illustration. The FP16
checkpoint includes its own text encoder, U-Net and VAE.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The launcher downloads the checkpoint from Hugging Face and the SD 1.5
configuration from ModelScope. The [A100 settings](../../../models/rev_animated_v122/config.json)
use 50 DDIM steps, guidance 7.5 and an empty negative prompt. The model
generates a 512 × 512 image on MLU590 from CPU-seeded noise.

```sh
bash tianyi/platforms/MLU_590/rev_animated_v122/run.sh \
    --prompt 'an illustration of a mountain village in morning mist' \
    --seed 42 --output /outputs/village.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model rev_animated_v122
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
