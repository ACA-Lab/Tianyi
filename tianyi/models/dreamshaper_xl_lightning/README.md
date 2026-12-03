# DreamShaper XL Lightning

Generate an image on one A100.

```sh
bash tianyi/models/dreamshaper_xl_lightning/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dreamshaper_xl_lightning/bench.png
```

The archived GenEval run loaded the model in FP16 and promoted its VAE to FP32 for decoding. It used Euler discrete sampling, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/Lykon/dreamshaper-xl-lightning/tree/561086c22aba3925b1e8803a73857f061635c7c3) · [Sampling parameters](config.json)

Generate and score 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model dreamshaper_xl_lightning
```

The archived detector marked 80/80 single-object and 14/20 two-object images correct. The mean category accuracy is **0.85**. [GenEval protocol](../../../evaluation/geneval/README.md)
