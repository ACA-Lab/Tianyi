# PixArt-LCM-XL/2 1024 MS on A100

[PixArt-LCM](https://huggingface.co/PixArt-alpha/PixArt-LCM-XL-2-1024-MS/tree/e153060b10990994d2ed31304b3224da47fbd740)
is a distilled text-to-image transformer. It generates 1024 × 1024 images in
four LCM steps with guidance set to zero.

## Inference

The launcher downloads the FP16 weights from Hugging Face. The caption
cleaner uses Beautiful Soup and ftfy before T5 tokenization.

```sh
bash tianyi/models/pixart_lcm_xl_2_1024_ms/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts
and CPU seeds 42–141 with caption cleaning enabled.

```sh
python3 evaluation/geneval/evaluate.py --model pixart_lcm_xl_2_1024_ms
```
