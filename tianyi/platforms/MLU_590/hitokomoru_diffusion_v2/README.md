# Hitokomoru Diffusion v2 on MLU590

[Hitokomoru Diffusion v2](https://huggingface.co/Linaqruf/hitokomoru-diffusion-v2) generates anime illustrations from text. The MLU590 runner shares the [checkpoint and sampling settings](../../../models/hitokomoru_diffusion_v2/config.json) with A100. It generates 512 × 728 images in FP16 with 50 DPM-Solver++ steps and guidance 12.

## Inference

To reproduce the A100 initial noise, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host. Run from the repository root. The first launch downloads the model from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/hitokomoru_diffusion_v2/run.sh \
    --prompt 'a traveler on a bridge in spring' --seed 42 \
    --output /outputs/hitokomoru_diffusion_v2/sample.png
```

## GenEval

The [evaluator](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The mean of the single-object and two-object accuracy rates was **0.31250** on MLU590 and **0.32500** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model hitokomoru_diffusion_v2
```
