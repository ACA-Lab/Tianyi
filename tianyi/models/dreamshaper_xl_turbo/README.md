# DreamShaper XL Turbo

Generate an image on one A100.

```sh
bash tianyi/models/dreamshaper_xl_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dreamshaper_xl_turbo/bench.png
```

The archived GenEval run loaded the model in FP16 and promoted its VAE to FP32 for decoding. It used Euler discrete sampling, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/Lykon/dreamshaper-xl-turbo/tree/402d2e0210f3d6ea01d91a4485869f31be633dca) · [Sampling parameters](config.json)

Generate and score 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model dreamshaper_xl_turbo
```

The archived detector marked 79/80 single-object and 11/20 two-object images correct. The mean category accuracy is **0.76875**. [GenEval protocol](../../../evaluation/geneval/README.md)
