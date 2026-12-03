# FLUX Boris Yeltsin LoRA

Apply the Boris Yeltsin LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/openfree/boris-yeltsin/tree/3e00908e070bb9ef97b811e9c72c5a4d69dcf540) · [Sampling settings](config.json)

```sh
bash tianyi/models/openfree_flux_boris_yeltsin/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/openfree_flux_boris_yeltsin/bench.png
```

GenEval accepted 78/80 single-object images and 12/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.7875**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model openfree_flux_boris_yeltsin
```
