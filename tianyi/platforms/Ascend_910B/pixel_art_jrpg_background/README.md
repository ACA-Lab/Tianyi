# Pixel-Art JRPG Background Generator on Ascend 910B

Sample with the [Hugging Face checkpoint](https://huggingface.co/ayhant/Pixel-Art-JRPG-Background-Generator) in 256 DDIM steps per image.

```bash
bash tianyi/platforms/Ascend_910B/pixel_art_jrpg_background/run.sh --seed 42 --output-dir /outputs/pixel_art_jrpg_background
```

Evaluate seeds 42–141 against the 20 [pixel art backgrounds](../../../../evaluation/clean_fid/pixel_art_backgrounds.json) using Clean-FID features extracted on the NPU.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model pixel_art_jrpg_background
```
