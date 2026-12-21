# ControlNet 1.1 Anime Lineart on MLU590

[Anime Lineart](https://huggingface.co/lllyasviel/control_v11p_sd15s2_lineart_anime/tree/9c03a1c4f055643faa78f5b6869189642b5b8f66) colors a line drawing from a text prompt. It runs SD 1.5 in FP16 at 512 × 512 with 20 UniPC steps and guidance 7.

## Inference

Save a 512 × 512 drawing with white lines on black as `outputs/lines.png`. Run from the repository root. The result is saved to `outputs/sample.png`.

```bash
tianyi/platforms/MLU_590/controlnet_sd15_lineart_anime_toonout25/run.sh \
    --image /outputs/lines.png --prompt "anime style illustration of a character" \
    --seed 42 --output /outputs/sample.png
```

## Evaluation

The evaluator extracts lines from 15 action and 10 pose images from [ToonOut](https://huggingface.co/datasets/joelseytre/toonout/tree/75aa491e642ad7259780f9ec5a10e89bd30c3a5b) (Muratori, Seytre et al., CC BY 4.0). It runs the [same detector](https://huggingface.co/lllyasviel/Annotators/tree/982e7edaec38759d914a963c48c4726685de7d96) on the generated images and compares the lines with a two-pixel tolerance.

```bash
python3 evaluation/toonout_lineart/evaluate_MLU590.py --model controlnet_sd15_lineart_anime_toonout25
```

Mean line F1 was 0.7456 on MLU590 and 0.7519 on A100. For a sample input, copy the first map from `outputs/controlnet_sd15_lineart_anime_toonout25/toonout-lineart-mlu590/conditions/000.png` to `outputs/lines.png`.
