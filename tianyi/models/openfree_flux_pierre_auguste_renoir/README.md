# FLUX Pierre-Auguste Renoir LoRA

Apply the Pierre-Auguste Renoir LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/openfree/pierre-auguste-renoir/tree/6ee541bec52ca5bf1bbbe00c962523fdf5c3182c) · [Sampling settings](config.json)

```sh
bash tianyi/models/openfree_flux_pierre_auguste_renoir/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/openfree_flux_pierre_auguste_renoir/bench.png
```

GenEval accepted 77/80 single-object images and 16/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.88125**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model openfree_flux_pierre_auguste_renoir
```
