# PixArt-LCM-XL/2 1024 MS on MLU590

PixArt-LCM is a text-to-image transformer distilled for few-step generation. The launcher downloads the [pinned PixArt checkpoint](https://huggingface.co/PixArt-alpha/PixArt-LCM-XL-2-1024-MS/tree/e153060b10990994d2ed31304b3224da47fbd740) and runs at 1024 × 1024 with four LCM steps, CFG 0 and seeded CPU noise. T5 runs on MLU with the original mixed-precision weights. The MLU kernels preserve the FP16 rounding used in the archived projection and VAE paths.

## Inference

```sh
bash tianyi/platforms/MLU_590/pixart_lcm_xl_2_1024_ms/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model pixart_lcm_xl_2_1024_ms
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and seeds 42–141. The pipeline cleans the prompts before T5 tokenization, matching the [A100 settings](../../../models/pixart_lcm_xl_2_1024_ms/config.json).
