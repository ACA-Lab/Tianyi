# FLUX.1 Schnell–Dev merged on MLU590

[FLUX.1 Schnell–Dev merged](https://huggingface.co/drbaph/FLUX.1-schnell-dev-merged/tree/10a47dc71831f3583e663f9c160713445347012e) is a text-to-image checkpoint that combines the two FLUX.1 variants. The MLU590 entry shares the 1024 × 1024, two-step FlowMatch sampler and guidance 3.5 used on A100. The VAE decodes in FP32, and the T5 output projections retain their FP32 weights.

## Inference

```sh
tianyi/platforms/MLU_590/flux_schnell_dev_merged/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_schnell_dev_merged
```
