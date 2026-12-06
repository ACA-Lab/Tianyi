# FLUX.2 Klein 9B on MetaX C500

FLUX.2 Klein 9B edits a reference image from a text instruction. C500 uses the same BF16 pipeline as A100, with model CPU offload and four denoising steps at 1024 × 1024, guidance 1.

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node. Accept the model terms on Hugging Face and set `HF_TOKEN` before the first run. [Checkpoint and access terms](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/tree/92196c8e11f7b6cf2b7493e037d8c5345c559216)

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/flux2_klein_9b_edit/run.sh \
  --image /assets/input.jpg --prompt "Turn this into a watercolor painting" \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux2_klein_9b_edit
```

The accepted C500 run scored **0.806** on the same 50 samples as A100, which scored **0.788**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
