# Kontext Try-On on MetaX C500

Kontext Try-On places a reference garment on a person using their portrait
and an agnostic clothing mask. It follows the author workflow with PuLID
identity conditioning, FLUX.1 Kontext FP8 weights, BF16 denoising, 12 Euler
steps, the simple schedule and guidance 2.5. The inference launcher
downloads the [try-on adapter and model components](https://huggingface.co/xuminglong/kontext-tryon/tree/93efcd8531bd23c27b152e6895f62261c7fe92e9)
on first use.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

Example inputs · [avatar.png](../../../models/kontext_tryon/avatar.png) · [example-shirt.png](../../../models/kontext_tryon/example-shirt.png) · [avatar-garment-mask.png](../../../models/kontext_tryon/avatar-garment-mask.png)

```bash
tianyi/platforms/MUXI_C500/kontext_tryon/run.sh \
  --image /workspace/tianyi/models/kontext_tryon/avatar.png \
          /workspace/tianyi/models/kontext_tryon/avatar-garment-mask.png \
          /workspace/tianyi/models/kontext_tryon/example-shirt.png \
  --prompt 'Put the supplied garment onto the person using the provided agnostic mask.' \
  --seed 42 --output /outputs/tryon.png
```

[VITON-HD evaluation](../../../../evaluation/viton_hd_edit/README.md) uses
the same 50 unpaired test cases, prompts and ImgEdit Judge rubric as A100.
C500 scored 3.01 out of 5, and A100 scored 3.02.

```bash
python3 -m evaluation.viton_hd_edit.evaluate_MUXIC500 --model kontext_tryon
```
