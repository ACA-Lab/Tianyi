# FFusionXL BASE on MLU590

[FFusionXL BASE](https://huggingface.co/FFusion/FFusionXL-BASE/tree/bef1f5e1dc758a3c0d2a4191b7646ef015a9284e) is an SDXL text-to-image model. The first run downloads the FP16 Diffusers weights from Hugging Face. Both platforms use the [same sampling settings](../../../models/ffusion_xl_base/config.json) for 768 × 768 images, 20 Euler ancestral steps and guidance 7.

## Inference

On a fresh cache, run this once on an A100 with PyTorch 2.6.0+cu124. Share `$HF_HOME/tianyi/a100-sincos` with the MLU host. The sampler uses these tables and the seed to generate the initial noise and each step's noise.

```sh
python3 -m scripts.build_mlu590_sincos
```

Run from the repository root on the MLU host.

```sh
bash tianyi/platforms/MLU_590/ffusion_xl_base/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/ffusion_xl_base/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ffusion_xl_base
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds 42–141. The CPU detector marked 79/80 single-object and 16/20 two-object prompts correct on both platforms. Mean category accuracy was **0.89375**.
