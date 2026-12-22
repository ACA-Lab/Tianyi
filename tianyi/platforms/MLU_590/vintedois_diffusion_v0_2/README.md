# Vintedois Diffusion v0.2 on MLU590

[Vintedois Diffusion v0.2](https://huggingface.co/22h/vintedois-diffusion-v0-2) generates images from short text prompts. The MLU590 runner shares the [checkpoint and sampling settings](../../../models/vintedois_diffusion_v0_2/config.json) with A100. It generates 512 × 512 images in FP16 with 25 PNDM steps and guidance 7.5.

## Inference

To reproduce the A100 initial noise, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host. Run from the repository root. The first launch downloads the model from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/vintedois_diffusion_v0_2/run.sh \
    --prompt 'a photo of a bench' --seed 42 \
    --output /outputs/vintedois_diffusion_v0_2/sample.png
```

## GenEval

The [evaluator](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The mean of the single-object and two-object accuracy rates was **0.53125** on MLU590 and **0.53750** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model vintedois_diffusion_v0_2
```
