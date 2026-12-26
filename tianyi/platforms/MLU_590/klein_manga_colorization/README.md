# FLUX.2 Klein manga colorization by reference

The manga colorization LoRA adds color to a grayscale comic page using a
separate color reference. The BF16 FLUX.2 Klein Base 9B pipeline resizes both
references to 512 × 512 and adds the author's `mngclranm,` trigger. It
generates at 512 × 512 with 50 steps, guidance 4, and a CPU generator.

The launcher downloads the pinned base and adapter into the shared Hugging
Face cache. Accept the base model terms and authenticate before the first run.
[Base model](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3)
· [Colorization adapter](https://huggingface.co/thedeoxen/FLUX.2-klein-9B-manga-colorization-by-reference-LORA/tree/f12718f072b6f3d0067c5bccedc5a479bf518685)

Example inputs · [avatar-line.png](../../../models/klein_manga_colorization/avatar-line.png) · [avatar.png](../../../models/klein_manga_colorization/avatar.png)

```sh
bash tianyi/platforms/MLU_590/klein_manga_colorization/run.sh \
  --image /workspace/tianyi/models/klein_manga_colorization/avatar-line.png \
          /workspace/tianyi/models/klein_manga_colorization/avatar.png \
  --seed 42 \
  --prompt 'Colorize the line drawing using the second image as a color reference.' \
  --output /outputs/color.png
```

Evaluation downloads the 50 Pepper&Carrot pages and uses the A100
colorization rubric. [Dataset and scoring](../../../../evaluation/peppercarrot_color/README.md)

```sh
python3 evaluation/peppercarrot_color/evaluate_MLU590.py --model klein_manga_colorization
```
