# Boreal FLUX Dev v2

Generate images on one A100 in FP16 on the GPU with FP32 VAE decoding. The archived settings used 1024 × 1024 pixels, 28 steps, guidance 3.5 and a CPU generator. [Weights](https://huggingface.co/kudzueye/boreal-flux-dev-v2/tree/c98240f43dfe45db68560625097d1a5b01c53150) · [Sampling settings](config.json)

```sh
bash tianyi/models/boreal_flux_dev_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/boreal_flux_dev_v2/bench.png
```

GenEval accepted 75/80 single-object and 12/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.76875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model boreal_flux_dev_v2
```
