# FLUX.2 [dev] on MetaX C500

FLUX.2 [dev] edits a reference image from a text instruction. C500 uses the same BF16 pipeline as A100, with sequential CPU offload, 50 denoising steps and guidance 4. The reference image determines the output size.

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node. Accept the model terms on Hugging Face and set `HF_TOKEN` before the first run. [Checkpoint and access terms](https://huggingface.co/black-forest-labs/FLUX.2-dev/tree/26afe3a78bb242c0a8bb181dcc8937bb16e5c66c)

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/flux2_dev/run.sh \
  --image /assets/input.jpg --prompt "Turn this into a watercolor painting" \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux2_dev
```

The accepted C500 run scored **0.802** on the same 50 samples as A100, which scored **0.774**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
