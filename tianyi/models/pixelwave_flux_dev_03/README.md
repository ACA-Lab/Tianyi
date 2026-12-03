# PixelWave FLUX.1-dev 03

Generate images on one A100 in BF16 with model CPU offload. The archived settings used 1024 × 1024 pixels, 30 steps, guidance 3.5 and a CPU generator. [Weights](https://huggingface.co/mikeyandfriends/PixelWave_FLUX.1-dev_03/tree/0da454d0c56e707e0b30b0581f1ff8596afef08c) · [Sampling settings](config.json)

```sh
bash tianyi/models/pixelwave_flux_dev_03/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pixelwave_flux_dev_03/bench.png
```

GenEval accepted 79/80 single-object and 17/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.91875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model pixelwave_flux_dev_03
```
