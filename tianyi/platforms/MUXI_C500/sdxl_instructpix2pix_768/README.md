# SDXL InstructPix2Pix 768 on MetaX C500

SDXL InstructPix2Pix edits an image from a text instruction.
The [shared pipeline](../../../models/sdxl_instructpix2pix_768/README.md)
resizes the RGB input to 768 × 768 and uses 30 Euler steps in FP16.
Text guidance is 3.0 and image guidance is 1.5.

## Inference

Build the [C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run
downloads [the checkpoint](https://huggingface.co/diffusers/sdxl-instructpix2pix-768/tree/06653d47f8d22f2c2205a5884d6a24c5e76d2ca7)
from Hugging Face.

Example input · [castle.jpg](../../../models/sdxl_instructpix2pix_768/castle.jpg)

```bash
bash tianyi/platforms/MUXI_C500/sdxl_instructpix2pix_768/run.sh \
  --image /workspace/tianyi/models/sdxl_instructpix2pix_768/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/sdxl_instructpix2pix_768/edit.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md#metax-c500) downloads
the dataset and Judge from Hugging Face. It runs the same 50 edits as
A100 and scores each result against its source image and instruction.

```bash
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model sdxl_instructpix2pix_768
```
