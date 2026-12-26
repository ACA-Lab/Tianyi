# ChenkinNoob XL v0.2 on MetaX C500

[ChenkinNoob XL v0.2](https://huggingface.co/ChenkinLab/ChenkinNoob-XL-V0.2/tree/95ce96bf86c51fcd93816e1234dbfeedf8226c53)
is an SDXL checkpoint for generating anime-style illustrations from text.
It uses 28 Euler ancestral steps at 1024 × 1024 with guidance 5.5.

## Inference

Build the [shared C500 image](../README.md#setup) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
the checkpoint and [SDXL configuration](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c)
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/chenkinnoob_xl_v0_2/run.sh \
  --prompt 'an illustration of a red fox beside a forest stream' --seed 42 \
  --output /outputs/chenkinnoob_xl_v0_2/fox.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#chenkinnoob-xl-on-c500)
scores the first 100 prompts on CPU. The guide includes the A100 command
for the same Euler ancestral settings.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chenkinnoob_xl_v0_2
```
