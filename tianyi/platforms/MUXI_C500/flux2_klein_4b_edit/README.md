# FLUX.2 Klein 4B on MetaX C500

FLUX.2 Klein 4B edits a reference image from a text instruction. C500 uses the same BF16 pipeline as A100, with model CPU offload and four denoising steps at 1024 × 1024, guidance 1. The first run downloads the pinned [FLUX.2 Klein 4B weights](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node.

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/flux2_klein_4b_edit/run.sh \
  --image /assets/input.jpg --prompt "Turn this into a watercolor painting" \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux2_klein_4b_edit
```

The accepted C500 run scored **0.792** on the same 50 samples as A100, which scored **0.824**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
