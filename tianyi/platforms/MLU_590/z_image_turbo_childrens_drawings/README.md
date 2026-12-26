# Children's Drawings on MLU590

[Children's Drawings](https://huggingface.co/ostris/z_image_turbo_childrens_drawings) is a LoRA for Z-Image-Turbo that gives images the look of a child's drawing. The launcher downloads the base model and LoRA at the revisions in the [A100 configuration](../../../models/z_image_turbo_childrens_drawings/config.json).

## Inference

The model runs in BF16 on MLU590 with FP32 attention. The CPU generates the initial noise and applies the complex rotary embeddings. The default request uses eight steps at 512 × 512 with guidance disabled.

```sh
bash tianyi/platforms/MLU_590/z_image_turbo_childrens_drawings/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/z_image_turbo_childrens_drawings/bench.png
```

## GenEval

The 100-prompt evaluation scored **0.20** on both A100 and MLU590. The CPU scorer gives equal weight to the single-object and two-object categories.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model z_image_turbo_childrens_drawings
```
