# PixelSmile on MLU590

PixelSmile changes the expression in a portrait using its preview LoRA on
Qwen-Image-Edit-2511. The author code crops the input to 512 × 512 and uses
50 steps with expression conditioning. The launcher splits the BF16 transformer
across two cards and downloads the pinned model and adapter.
[Author code](https://github.com/Ammmob/PixelSmile/tree/904624630b2675b2137300a1eaf10f1f3dc1bfa8) · [Weights](https://huggingface.co/PixelSmile/PixelSmile/tree/c9a15a2f544f1af6c3daa38800f54388099bb21a)

## Inference

Example input · [portrait.jpg](../../../models/pixelsmile/portrait.jpg)

```bash
MLU_CARDS=0,1 bash tianyi/platforms/MLU_590/pixelsmile/run.sh \
  --image /workspace/tianyi/models/pixelsmile/portrait.jpg \
  --expression happy \
  --scale 1.0 --seed 42 --output /outputs/pixelsmile.png
```

## Evaluation

The evaluator downloads the 50 portraits and expression labels from FFE-Bench
and scores the edited images with ImgEdit Judge.

```bash
python3 evaluation/ffe_expression/evaluate_MLU590.py --model pixelsmile
```
