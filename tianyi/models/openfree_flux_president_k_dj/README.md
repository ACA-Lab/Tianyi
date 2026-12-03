# FLUX President K-DJ LoRA

Apply the President K-DJ LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/openfree/president-k-dj/tree/b36681f9579a91b539e9e7b4ab30bd48147d2181) · [Sampling settings](config.json)

```sh
bash tianyi/models/openfree_flux_president_k_dj/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/openfree_flux_president_k_dj/bench.png
```

GenEval accepted 79/80 single-object images and 14/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.84375**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model openfree_flux_president_k_dj
```
