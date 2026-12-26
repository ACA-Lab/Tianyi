# BracingEvoMix v1 on MetaX C500

[BracingEvoMix v1](https://huggingface.co/sazyou-roukaku/BracingEvoMix/tree/fc6b0c84c209824bcf961185ec3f4b9c1c591699)
is an SD 1.5 merge for illustrated scenes. This [preset](config.json)
encodes both prompts with the penultimate CLIP layer (WebUI CLIP skip 2).
It uses [EasyNegative](https://huggingface.co/datasets/gsdf/EasyNegative/tree/60067b257337df8d7879142d870944fe4c6ab20d)
as the negative prompt.

## Inference

Build the [shared image](../README.md#setup) and set `MUXI_RENDER_DEVICE` to your render node.
The first run fetches the checkpoint and embedding from Hugging Face and
the SD 1.5 pipeline configuration from ModelScope.

```sh
bash tianyi/platforms/MUXI_C500/bracing_evo_mix_v1/run.sh \
    --prompt 'a blue train passing a cherry tree' --seed 42 --output /outputs/train.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.
The sampler uses DDIM at 512 × 512 for 50 steps with guidance 7.5.
The text encoder and UNet run in FP16 and the VAE decodes in FP32.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bracing_evo_mix_v1
```
