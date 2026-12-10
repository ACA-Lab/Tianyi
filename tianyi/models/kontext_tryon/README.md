# Kontext Try-On

This workflow builds a garment-and-person reference from the supplied garment
and clothing mask. It uses the original portrait for PuLID identity
conditioning and runs FLUX.1 Kontext FP8 with the try-on and Turbo LoRAs.
It follows author workflow `1939762212267593730`. The archived run used one
A100, 12 Euler steps, the simple scheduler, and guidance 2.5.

Example inputs · [avatar.png](avatar.png) · [example-shirt.png](example-shirt.png) · [avatar-garment-mask.png](avatar-garment-mask.png)

The person and agnostic garment mask are aligned.

```bash
bash tianyi/models/kontext_tryon/run.sh \
    --image /workspace/tianyi/models/kontext_tryon/avatar.png /workspace/tianyi/models/kontext_tryon/avatar-garment-mask.png /workspace/tianyi/models/kontext_tryon/example-shirt.png \
    --prompt "Put the supplied garment onto the person using the provided agnostic mask." \
    --output outputs/tryon.png
python3 -m evaluation.viton_hd_edit.evaluate --model kontext_tryon
```

The archived result was **3.02 / 5 = 0.604** over 50 unpaired VITON-HD test
cases. The evaluator downloads the original VITON-HD inputs, runs the workflow,
and applies the frozen ImgEdit Judge rubric.

[Try-on weights](https://huggingface.co/xuminglong/kontext-tryon/tree/93efcd8531bd23c27b152e6895f62261c7fe92e9) · [VITON-HD dataset](https://github.com/shadow2496/VITON-HD)
