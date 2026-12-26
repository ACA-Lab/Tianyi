# Kontext Try-On on MLU590

Kontext Try-On applies a garment to a portrait using an agnostic mask, with
PuLID for identity conditioning. It uses the author's FLUX.1 Kontext FP8
workflow with the Turbo LoRA at 1.0 and try-on LoRA at 1.2. Sampling uses 12 Euler
steps, the simple scheduler and guidance 2.5. PuLID face analysis uses the
same CPU provider as the recorded A100 run.
[Try-on weights](https://huggingface.co/xuminglong/kontext-tryon/tree/93efcd8531bd23c27b152e6895f62261c7fe92e9)

Build the shared image and pass the person, mask and garment in that order.

Example inputs · [avatar.png](../../../models/kontext_tryon/avatar.png) · [example-shirt.png](../../../models/kontext_tryon/example-shirt.png) · [avatar-garment-mask.png](../../../models/kontext_tryon/avatar-garment-mask.png)

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles/
bash tianyi/platforms/MLU_590/kontext_tryon/run.sh \
  --image /workspace/tianyi/models/kontext_tryon/avatar.png \
          /workspace/tianyi/models/kontext_tryon/avatar-garment-mask.png \
          /workspace/tianyi/models/kontext_tryon/example-shirt.png \
  --prompt 'Put the supplied garment onto the person using the provided agnostic mask.' \
  --output /outputs/tryon.png
```

Evaluation downloads the same 50 unpaired VITON-HD test cases as A100 and runs
the ImgEdit Judge on the person, mask and garment references.

```bash
python3 evaluation/viton_hd_edit/evaluate_MLU590.py --model kontext_tryon
```
