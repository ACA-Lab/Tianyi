# Balloon Art Diffusion on MLU590

[Balloon Art Diffusion](https://huggingface.co/Fictiverse/Stable_Diffusion_BalloonArt_Model) turns text prompts into images of twisted balloon sculptures. The MLU590 runner shares the [checkpoint and sampling settings](../../../models/balloon_art_diffusion/config.json) with A100. It generates 512 × 512 images in FP16 with 25 PNDM steps and guidance 7.0.

## Inference

To reproduce the A100 initial noise, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host. Run from the repository root. The first launch downloads the model from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/balloon_art_diffusion/run.sh \
    --prompt 'a balloon sculpture of a red fox' --seed 42 \
    --output /outputs/balloon_art_diffusion/sample.png
```

## GenEval

The [evaluator](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The mean of the single-object and two-object accuracy rates was **0.62500** on MLU590 and **0.61875** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model balloon_art_diffusion
```
