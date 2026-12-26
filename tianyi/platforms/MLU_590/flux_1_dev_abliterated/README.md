# FLUX.1-dev Abliterated on MLU590

[FLUX.1-dev Abliterated](https://huggingface.co/aoxo/flux.1dev-abliterated/tree/9792b030e7dc1631548b441783cb96165fec5040) is a FLUX.1-dev text-to-image variant. The launcher downloads the pinned Diffusers checkpoint and uses the A100 sampling settings of 1024 × 1024, 28 FlowMatch Euler steps, guidance 3.5 and a CPU generator. It keeps the archived FP32 T5 output projections and VAE decode with FP16 denoising.

## Inference

```sh
bash tianyi/platforms/MLU_590/flux_1_dev_abliterated/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_1_dev_abliterated
```

The archived 100-prompt GenEval scores were 0.97500 on MLU590 and 1.00000 on A100.
