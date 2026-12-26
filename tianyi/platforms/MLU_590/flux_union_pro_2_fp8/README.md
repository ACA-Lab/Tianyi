# FLUX Union Pro 2.0 FP8 on MLU590

[Union Pro 2.0 FP8](https://huggingface.co/ABDALLALSWAITI/FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8) guides FLUX.1-dev with a fixed Canny edge map. The launcher downloads the map and ControlNet from Hugging Face and [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope. It converts the stored FP8 weights to BF16 and runs one layer at a time on MLU590.

## Inference

The sampler uses the shared frequency cache. On a new installation, run `python3 -m scripts.build_mlu590_sincos` once on an A100 with CUDA 12.4 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host.

```sh
bash tianyi/platforms/MLU_590/flux_union_pro_2_fp8/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

The [shared configuration](../../../models/flux_union_pro_2_fp8/config.json) sets the output to 512 × 768 and guidance to 3.5. ControlNet applies a weight of 0.7 for the first 24 of 30 steps.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_union_pro_2_fp8
```

[GenEval](../../../../evaluation/geneval/README.md) uses the same edge map for all 100 prompts with seeds 42–141. The CPU detector counted 11/80 single-object and 0/20 two-object successes on each platform. The mean across categories was **0.06875** on both platforms.
