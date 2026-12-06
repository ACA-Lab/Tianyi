# FLUX.1 Kontext Dev on MetaX C500

FLUX.1 Kontext Dev edits a reference image from a text instruction. The shared BF16 pipeline receives the original RGB image and chooses the output dimensions. It uses model CPU offload, 28 denoising steps, guidance 2.5 and a CPU seed. The first run downloads the pinned [ModelScope weights](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/tree/5c690de7673c75afa6fa81d0f5f198216f088d33).

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/flux1_kontext_dev/run.sh \
  --image /assets/input.jpg --prompt "Turn this into a watercolor painting" \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux1_kontext_dev
```

The Judge uses the 47-image scoring subset, which excludes cases 433, 1020 and 1026. C500 scored **0.688** and A100 scored **0.682** on this subset. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
