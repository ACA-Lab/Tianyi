# FLUX.1 Kontext Dev on MetaX C500

FLUX.1 Kontext Dev edits a reference image from a text instruction. The shared BF16 pipeline receives the original RGB image and chooses the output dimensions. It uses model CPU offload, 28 denoising steps, guidance 2.5 and a CPU seed. The first run downloads the pinned [ModelScope weights](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/tree/5c690de7673c75afa6fa81d0f5f198216f088d33).

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [castle.jpg](../../../models/flux1_kontext_dev/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/flux1_kontext_dev/run.sh \
  --image /workspace/tianyi/models/flux1_kontext_dev/castle.jpg \
  --prompt 'Add a small wooden chair' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Prepare [ImgEdit](../../../../evaluation/imgedit/README.md) on C500. The benchmark
skips cases 433, 1020 and 1026 before inference and keeps the original seeds
for the remaining 47 edits.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux1_kontext_dev --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux1_kontext_dev --phase generate
```

Share or copy `outputs/flux1_kontext_dev/imgedit47_muxic500/` to the same
path on the A100 host and run the ImgEdit Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux1_kontext_dev --phase score
```

On this subset, the Judge scored the C500 edits **0.688** and the A100 edits **0.682**.
