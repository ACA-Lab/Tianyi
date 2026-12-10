# FLUX.2 Klein RefControl Lineart

This FLUX.2 Klein Base 9B LoRA colorizes lineart using a separate color
reference. The script adds the adapter's `refcontrol,` trigger and
resizes both inputs to 512 × 512. It uses BF16, 50 sampling steps,
guidance 4, and a CPU seed.

The launcher downloads the pinned base and adapter from Hugging Face.
Accept the base model terms and authenticate before the first run.
[Base weights](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3)
· [Lineart LoRA](https://huggingface.co/thedeoxen/refcontrol-FLUX.2-klein-9B-reference-lineart-lora/tree/140f26de5b6006f6d455ecee417be774a1c054e8)

Put both inputs in the mounted output directory and pass the lineart first.

```sh
bash tianyi/platforms/MLU_590/klein_refcontrol_lineart/run.sh \
    --image /outputs/lineart.png /outputs/reference.jpg --seed 42 \
    --prompt "Use the colored character reference to render the character and scene following the lineart structure and contours." \
    --output /outputs/colorized.png
```

The evaluator downloads the 50 Pepper&Carrot comic pages, extracts the
AnyLine maps, and scores the generated pages using ImgEdit Judge.
[Dataset and scoring](../../../../evaluation/peppercarrot_lineart/README.md)

```sh
python3 evaluation/peppercarrot_lineart/evaluate_MLU590.py --model klein_refcontrol_lineart
```
