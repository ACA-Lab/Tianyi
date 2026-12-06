# FLUX.2 Klein 4B FP8 on MetaX C500

This FLUX.2 Klein release edits a reference image from a text instruction. It stores the denoiser weights in scaled FP8. The shared A100 loader restores them to BF16 and generates 1024 × 1024 edits in four denoising steps with guidance 1. The first run downloads the [FP8 checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8/tree/5b4408e59397a4a37ccb46afe426d8ed86379441) and the [base model components](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node.

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/flux2_klein_4b_fp8_edit/run.sh \
  --image /assets/input.jpg --prompt "Turn this into a watercolor painting" \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux2_klein_4b_fp8_edit
```

The accepted C500 run scored **0.784** on the same 50 samples as A100, which scored **0.806**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
