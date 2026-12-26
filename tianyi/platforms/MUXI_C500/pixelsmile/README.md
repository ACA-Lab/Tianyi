# PixelSmile on MetaX C500

PixelSmile edits a portrait's expression using the preview LoRA and Qwen-Image-Edit-2511. It uses the author's 512 × 512 conditioning crop and 50 denoising steps in BF16. The C500 runner offloads model components to CPU between uses and downloads the pinned weights on the first run. [Base model](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) · [PixelSmile adapter](https://huggingface.co/PixelSmile/PixelSmile/tree/c9a15a2f544f1af6c3daa38800f54388099bb21a)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [portrait.jpg](../../../models/pixelsmile/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/pixelsmile/run.sh \
  --image /workspace/tianyi/models/pixelsmile/portrait.jpg \
  --expression happy \
  --scale 1.0 --seed 42 --output /outputs/pixelsmile.png
```

## Evaluation

The A100 Judge configuration scored the 50 archived C500 outputs **0.658** and the A100 outputs **0.656**. [FFE-Bench evaluation](../../../../evaluation/ffe_expression/README.md)

```sh
python3 -m evaluation.ffe_expression.evaluate_MUXIC500 --model pixelsmile
```
