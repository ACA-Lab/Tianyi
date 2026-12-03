# FLUX Vintage Ads LoRA

Apply the Vintage Ads LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/multimodalart/vintage-ads-flux/tree/ec5e2dbc1ff3b5a60ade6fb7ef3e56c6f3801e0d) · [Sampling settings](config.json)

```sh
bash tianyi/models/multimodalart_flux_vintage_ads/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/multimodalart_flux_vintage_ads/bench.png
```

GenEval accepted 78/80 single-object images and 19/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.9625**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model multimodalart_flux_vintage_ads
```
