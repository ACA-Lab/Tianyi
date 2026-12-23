# ChenkinNoob XL v0.2

[ChenkinNoob XL](https://huggingface.co/ChenkinLab/ChenkinNoob-XL-V0.2/tree/95ce96bf86c51fcd93816e1234dbfeedf8226c53) generates anime illustrations from text. The launcher downloads the checkpoint and [SDXL configuration](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) from Hugging Face.

## Inference

The default preset generates a 1024 × 1024 image with 28 Euler ancestral steps and guidance 5.5. The UNet runs in FP16 and the VAE decodes in FP32.

```sh
bash tianyi/models/chenkinnoob_xl_v0_2/run.sh \
    --prompt 'a red fox in a snowy forest' --seed 42 --output /outputs/fox.png
```

## Evaluation

GenEval uses the first 100 prompts and seeds 42–141. The CPU scorer averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate.py --model chenkinnoob_xl_v0_2
```
