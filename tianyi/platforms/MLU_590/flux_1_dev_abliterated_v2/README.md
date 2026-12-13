# FLUX.1-dev Abliterated v2 on MLU590

[Abliterated v2](https://huggingface.co/aoxo/flux.1dev-abliteratedv2/tree/38d406ff77c7bc53496d259dc935997d9c917f01) is a text-to-image checkpoint derived from FLUX.1-dev. It uses the same [sampling settings](../../../models/flux_1_dev_abliterated_v2/config.json) as the A100 run.

## Inference

Run from the repository root. The launcher downloads the pinned Diffusers files from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/flux_1_dev_abliterated_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_1_dev_abliterated_v2/bench.png
```

The CPU generates the initial noise. One MLU590 runs 28 steps at 1024 × 1024 with guidance 3.5. The pipeline loads in FP16. The Transformers loader keeps the T5 feed-forward output projections in FP32, and the VAE also decodes in FP32.

## GenEval

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_1_dev_abliterated_v2
```

The [GenEval subset](../../../../evaluation/geneval/README.md) uses seeds 42–141, one per prompt. The score averages accuracy on 80 single-object prompts and 20 two-object prompts.
