# FLUX President PJH LoRA

Apply the President PJH LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/openfree/president-pjh/tree/6d920653a67f57dd8d3203de4f311a2f5a18e865) · [Sampling settings](config.json)

```sh
bash tianyi/models/openfree_flux_president_pjh/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/openfree_flux_president_pjh/bench.png
```

GenEval accepted 77/80 single-object images and 16/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.88125**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model openfree_flux_president_pjh
```
