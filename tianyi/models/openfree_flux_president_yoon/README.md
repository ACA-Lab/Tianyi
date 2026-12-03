# FLUX President Yoon LoRA

Apply the President Yoon LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/openfree/korea-president-yoon/tree/4d8532117c811eb0dc3296868fc34e903561b6af) · [Sampling settings](config.json)

```sh
bash tianyi/models/openfree_flux_president_yoon/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/openfree_flux_president_yoon/bench.png
```

GenEval accepted 76/80 single-object images and 10/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.725**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model openfree_flux_president_yoon
```
