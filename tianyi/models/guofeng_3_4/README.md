# GuoFeng 3.4 on A100

[GuoFeng 3.4](https://huggingface.co/xiaolxl/GuoFeng3/tree/9d5b9ff2e31660ec58bfb552468aca42faabe12d)
is a text-to-image checkpoint for Chinese-style illustrations.

## Inference

The first run downloads the weights from Hugging Face. The text encoder and
UNet run in FP16, and the VAE decodes in FP32.

```sh
bash tianyi/models/guofeng_3_4/run.sh \
    --prompt 'a mountain village in the mist' --seed 42 --output /outputs/village.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts
and CPU seeds 42–141. The [preset](config.json) uses 50 DDIM steps at 1024 × 1024 with guidance 5.

```sh
python3 evaluation/geneval/evaluate.py --model guofeng_3_4
```
