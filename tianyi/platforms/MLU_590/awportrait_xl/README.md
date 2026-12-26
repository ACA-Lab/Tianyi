# AWPortrait XL v1.1 on MLU590

AWPortrait XL is an SDXL checkpoint for portrait and fashion photography. The launcher downloads the [author's checkpoint](https://huggingface.co/awplanet/AWPortraitXL/tree/48bef88a7bfa7d318747f5194b8296128e864aef) and shares the A100 sampling configuration. It uses DPM++ 2M Karras, 768 × 1152 pixels, 30 steps and guidance 3, with CPU seeds and FP32 VAE decoding.

```sh
tianyi/platforms/MLU_590/awportrait_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model awportrait_xl
```

The 100-prompt [GenEval](../../../../evaluation/geneval/README.md) retest scored 0.84375 on both platforms.
