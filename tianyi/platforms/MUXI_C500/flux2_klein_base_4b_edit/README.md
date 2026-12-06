# FLUX.2 Klein Base 4B on MetaX C500

FLUX.2 Klein Base 4B edits a reference image from a text instruction. C500 keeps the BF16 pipeline on the card and uses the A100 sampling settings of 50 denoising steps, guidance 4 and a 1024 × 1024 output. The first run downloads the pinned weights. [FLUX.2 Klein Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/tree/a3b4f4849157f664bdbc776fd7453c2783562f4d)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/flux2_klein_base_4b_edit/run.sh \
  --image /assets/input.jpg --prompt "Turn this into a watercolor painting" \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux2_klein_base_4b_edit
```

The accepted C500 run scored **0.714** on the same 50 samples as A100, which scored **0.712**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
