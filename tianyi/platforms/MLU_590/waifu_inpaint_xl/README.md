# Waifu-Inpaint-XL on MLU590

[Waifu-Inpaint-XL](https://huggingface.co/ShinoharaHare/Waifu-Inpaint-XL/tree/a33e08f2ce957d0bd9974edddbe70fcd9b8f1680) is an SDXL inpainting checkpoint trained for anime-style images. The ImgEdit route covers the original image with a white mask. The pipeline resizes both to 768 × 768 and runs in FP16 with Euler scheduling, 28 requested steps and guidance 5.

## Inference

Accept the model's Hugging Face access terms and export `HF_TOKEN`.

Example input · [castle.jpg](../../../models/waifu_inpaint_xl/castle.jpg)

```bash
tianyi/platforms/MLU_590/waifu_inpaint_xl/run.sh \
  --image /workspace/tianyi/models/waifu_inpaint_xl/castle.jpg \
  --prompt 'Give the castle an anime background style.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model waifu_inpaint_xl
```

A100 and MLU590 both scored 0.402 on the same 50 ImgEdit cases.
