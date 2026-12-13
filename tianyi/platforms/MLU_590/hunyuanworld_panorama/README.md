# HunyuanWorld-1 PanoDiT-Text on MLU590

[PanoDiT-Text](https://huggingface.co/tencent/HunyuanWorld-1/tree/43c47e7c5d7e5c6ac0f8410cb1df31a4af815d88/HunyuanWorld-PanoDiT-Text) generates a 360° panorama from a text prompt. The [author’s pipeline](https://github.com/Tencent-Hunyuan/HunyuanWorld-1.0/tree/57fa9f3a79eae1079c279968cdb9d82c75fa7c86) uses FLUX.1-dev with a panorama LoRA. The text encoders, transformer and VAE run on MLU in BF16. Between stages the pipeline moves idle components back to host memory.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). Request [FLUX.1-dev access](https://huggingface.co/black-forest-labs/FLUX.1-dev) and set `HF_TOKEN` for the first download. From the repository root, run

```sh
bash tianyi/platforms/MLU_590/hunyuanworld_panorama/run.sh \
    --prompt 'A river winding through a redwood forest' --seed 42 --output /outputs/panorama.png
```

The [shared settings](../../../models/hunyuanworld_panorama/config.json) produce a 1920 × 960 image in 50 steps with guidance 30.

## Evaluation

```sh
python3 evaluation/hunyuanworld_panorama/evaluate_MLU590.py --model hunyuanworld_panorama
```

The test generates one panorama from the fixed forest prompt at seed 42. The same CPU [CLIP scorer](../../../../evaluation/hunyuanworld_panorama/evaluate.py) as A100 measures text alignment on this image. It does not evaluate 3D geometry. Look for `panorama.png` and `clip_score.json` in `outputs/hunyuanworld_panorama/`.
