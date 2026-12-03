# FLUX.1 Krea Dev

Generate a 1024 × 1024 image on one A100 with BF16 with model CPU offload. The recorded pipeline used 28 steps, guidance 4.5 and a CPU generator. [Model](https://huggingface.co/black-forest-labs/FLUX.1-Krea-dev/tree/8162a9c7b05a641be098422bf2fcf335615c2f28) · [Checkpoint and sampling settings](config.json)

```sh
bash tianyi/models/flux_1_krea_dev/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_1_krea_dev/bench.png
```

In the archived 100-prompt evaluation GenEval accepted 79/80 single-object and 17/20 two-object images. Mean category accuracy was **0.91875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_1_krea_dev
```
