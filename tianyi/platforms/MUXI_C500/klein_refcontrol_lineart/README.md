# FLUX.2 Klein RefControl Lineart on MetaX C500

[RefControl Lineart](https://huggingface.co/thedeoxen/refcontrol-FLUX.2-klein-9B-reference-lineart-lora)
colors a drawing using a second image as the color reference. Supply the
lineart first and the reference second. The runner adds the `refcontrol`
trigger to the prompt.

## Inference

Follow the [C500 setup](../README.md#setup) for one card. Accept the
[FLUX.2 Klein Base 9B terms](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B)
and set `HF_TOKEN` for the first download. Place both input images in `outputs/`.

```sh
bash tianyi/platforms/MUXI_C500/klein_refcontrol_lineart/run.sh \
  --image /outputs/drawing.png /outputs/reference.jpg \
  --prompt "Color the drawing using the reference" --seed 42 \
  --output /outputs/colored.png
```

The BF16 pipeline uses model CPU offload, resizes both images to 512 × 512
and runs 50 steps with guidance 4.

## Evaluation

Follow the [Pepper&Carrot evaluation](../../../../evaluation/peppercarrot_lineart/README.md#metax-c500)
to prepare the 50 pairs on the A100 host. Generate the color pages on C500,
then score them on the A100 host with the same ImgEdit Judge as the reference.

```sh
python3 -m evaluation.peppercarrot_lineart.evaluate_MUXIC500 --model klein_refcontrol_lineart --phase generate
```
