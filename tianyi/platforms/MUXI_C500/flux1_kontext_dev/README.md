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

Prepare the 50 [ImgEdit](../../../../evaluation/imgedit/README.md) inputs
on C500 and generate one edit per image.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux1_kontext_dev --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux1_kontext_dev --phase generate
```

Share or copy `outputs/flux1_kontext_dev/imgedit50_muxic500/` to the same
path on the A100 host. Run the Judge there. It skips cases 433, 1020 and
1026 and keeps the original seeds for the 47 scored images.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux1_kontext_dev --phase score
```

On this subset, the Judge scored the C500 edits **0.688** and the A100 edits **0.682**.
