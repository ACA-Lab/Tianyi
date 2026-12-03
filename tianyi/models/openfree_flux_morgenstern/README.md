# FLUX Morgenstern LoRA

Apply the Morgenstern LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/openfree/morgenstern/tree/6ae0be9fe412eefa63f947d2ab2bfae1094ab403) · [Sampling settings](config.json)

```sh
bash tianyi/models/openfree_flux_morgenstern/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/openfree_flux_morgenstern/bench.png
```

GenEval accepted 24/80 single-object images and 3/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.225**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model openfree_flux_morgenstern
```
