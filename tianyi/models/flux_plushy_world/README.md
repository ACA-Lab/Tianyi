# Plushy World FLUX

Apply the adapter to FLUX.1-dev in BF16 with model CPU offload on one A100. The archived run used 512 × 512 pixels, 20 steps, guidance 3.5 and a CUDA generator. The GenEval prompts were passed verbatim and omit the model card’s `3dcndylnd style` trigger. [Adapter](https://huggingface.co/alvdansen/plushy-world-flux/tree/1c55f0319860d5ee982c34a79834fc3dc7ac02be) · [Sampling settings](config.json)

```sh
bash tianyi/models/flux_plushy_world/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_plushy_world/bench.png
```

The official detector accepted 78/80 single-object and 14/20 two-object images. The mean category accuracy for the archived 100 prompts was **0.8375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_plushy_world
```
