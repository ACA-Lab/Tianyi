# FLUX Winslow Homer LoRA

Apply the Winslow Homer LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/openfree/winslow-homer/tree/e23cbd429b5d1a70fce2032c73eda758e98909a5) · [Sampling settings](config.json)

```sh
bash tianyi/models/openfree_flux_winslow_homer/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/openfree_flux_winslow_homer/bench.png
```

GenEval accepted 78/80 single-object images and 15/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.8625**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model openfree_flux_winslow_homer
```
