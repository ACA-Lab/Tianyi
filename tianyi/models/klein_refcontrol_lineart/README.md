# FLUX.2 Klein RefControl Lineart

Example inputs · [drawing.png](drawing.png) · [reference.jpg](reference.jpg)

```sh
tianyi/models/klein_refcontrol_lineart/run.sh --image /workspace/tianyi/models/klein_refcontrol_lineart/drawing.png /workspace/tianyi/models/klein_refcontrol_lineart/reference.jpg \
  --prompt "Color the drawing using the reference" --output /outputs/colored.png
```

The first input is the lineart and the second is the color reference. The adapter uses BF16 with model CPU offload on one A100. Hugging Face access to the gated base model is required. [Adapter](https://huggingface.co/thedeoxen/refcontrol-FLUX.2-klein-9B-reference-lineart-lora) · [Base](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B)

See [Pepper&Carrot AnyLine](../../../evaluation/peppercarrot_lineart/) for the 50-image evaluation.
