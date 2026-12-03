# FLUX Paul Cézanne LoRA

Apply the Paul Cézanne LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/openfree/paul-cezanne/tree/07e6bf6eef324ea6474010c43720744239d516de) · [Sampling settings](config.json)

```sh
bash tianyi/models/openfree_flux_paul_cezanne/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/openfree_flux_paul_cezanne/bench.png
```

GenEval accepted 80/80 single-object images and 16/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.9**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model openfree_flux_paul_cezanne
```
