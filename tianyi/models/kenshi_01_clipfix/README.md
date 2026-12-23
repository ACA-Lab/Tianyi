# Kenshi 01 on A100

Kenshi 01 is a Stable Diffusion checkpoint for anime illustrations.
The launcher uses [Pruned](https://huggingface.co/SweetLuna/Kenshi/blob/df91362aaa3307adb89e4dec81e1f05cad5646eb/KENSHI%2001/KENSHI01_Pruned.safetensors)
for both inference and GenEval. The directory keeps its original name for existing scripts.

## Inference

The first run downloads the weights from Hugging Face. The text encoder and
UNet run in FP16, and the VAE decodes in FP32.

```sh
bash tianyi/models/kenshi_01_clipfix/run.sh \
    --prompt 'a mountain village in the mist' --seed 42 --output /outputs/village.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts
and CPU seeds 42–141. The [preset](config.json) uses 50 PNDM steps at 512 × 512 with guidance 7.5.

```sh
python3 evaluation/geneval/evaluate.py --model kenshi_01_clipfix
```
