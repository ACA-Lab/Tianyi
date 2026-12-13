# BracingEvoMix v1 on MLU590

[BracingEvoMix v1](https://huggingface.co/sazyou-roukaku/BracingEvoMix/tree/fc6b0c84c209824bcf961185ec3f4b9c1c591699)
is an SD 1.5 merge for illustrated scenes. This [preset](../../../models/bracing_evo_mix_v1_easynegative/config.json)
encodes both prompts with the penultimate CLIP layer (WebUI CLIP skip 2).
It uses [EasyNegative](https://huggingface.co/datasets/gsdf/EasyNegative/tree/60067b257337df8d7879142d870944fe4c6ab20d)
as the negative prompt.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and run from the repository root.
The first run fetches the checkpoint and embedding from Hugging Face and
the SD 1.5 pipeline configuration from ModelScope.

```sh
bash tianyi/platforms/MLU_590/bracing_evo_mix_v1_easynegative/run.sh \
    --prompt 'a blue train passing a cherry tree' --seed 42 --output /outputs/train.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.
Both platforms use DDIM at 512 × 512 for 50 steps with guidance 7.5.
The text encoder and UNet run in FP16 and the VAE decodes in FP32.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model bracing_evo_mix_v1_easynegative
```
