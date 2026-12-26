# FLUX.1-dev ControlNet Union Pro 2.0 on MLU590

[Shakker Labs’ Union Pro 2.0](https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0) guides FLUX.1-dev with a control image. This example uses the author’s Canny edges. The [A100 settings](../../../models/shakker_flux_union_pro_2/config.json) produce a 512 × 768 image in 30 steps with guidance 3.5. ControlNet runs at strength 0.7 for the first 80% of the steps.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The runner downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the ControlNet weights and Canny image from Hugging Face. The model runs in BF16 on one MLU590 with model CPU offload.

The VAE and diffusion sampler draw noise in that order from the same seed. For a fresh cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host.

```bash
bash tianyi/platforms/MLU_590/shakker_flux_union_pro_2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model shakker_flux_union_pro_2
```

[GenEval](../../../../evaluation/geneval/README.md) reuses the same Canny image for 100 prompts with seeds 42–141. The CPU scorer averages the single-object and two-object scores equally. Images and scores go to `outputs/shakker_flux_union_pro_2/geneval100-mlu590/`.
