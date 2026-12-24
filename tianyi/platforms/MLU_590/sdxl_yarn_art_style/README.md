# SDXL Yarn Art Style on MLU590

This LoRA renders objects as knitted yarn. The launcher appends `Yarn art style`
and uses the negative prompt `unfocused, blurry, grainy`.

## Inference

From the repository root, run the [MLU590 image](../../../../dockerfiles/README.md).
The launcher downloads the [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
and the [LoRA](https://huggingface.co/Norod78/SDXL-YarnArtStyle-LoRA/tree/8432348c36eb709d29f2a79520c64245ef371085).
It generates a 512 × 512 image with 50 Euler steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/sdxl_yarn_art_style/run.sh \
    --prompt 'a blue whale surfacing beside a boat' --seed 42 --output /outputs/sdxl_yarn_art_style.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The MLU generates one image per prompt. The CPU scores
the images in the same container image.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sdxl_yarn_art_style
```
