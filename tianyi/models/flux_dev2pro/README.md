# FLUX Dev2Pro

Use the publisher’s three transformer shards with the FLUX.1-dev text encoders and VAE on one A100. The archived run generated 1024 × 1024 images in BF16 with model CPU offload, using 50 steps, guidance 3.5 and a CPU generator. [Transformer](https://huggingface.co/ashen0209/Flux-Dev2Pro/tree/09a982b0fcb46e15c82f102b658dfc1e2f1109b6) · [Sampling settings](config.json)

```sh
bash tianyi/models/flux_dev2pro/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_dev2pro/bench.png
```

GenEval accepted 77/80 single-object and 12/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.78125**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_dev2pro
```
