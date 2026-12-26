# FLUX.1 Kontext Dev on MLU590

FLUX.1 Kontext Dev edits a source image from a text instruction. The shared image downloads the [BF16 checkpoint](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/tree/5c690de7673c75afa6fa81d0f5f198216f088d33). The pipeline picks a resolution from the source image and uses 28 FlowMatch Euler steps with guidance 2.5.

Example input · [castle.jpg](../../../models/flux1_kontext_dev/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/flux1_kontext_dev/run.sh \
  --image /workspace/tianyi/models/flux1_kontext_dev/castle.jpg \
  --prompt 'Add a small wooden chair' \
  --seed 42 --output /outputs/edit.png
```

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model flux1_kontext_dev
```

Both evaluators use the same 47 ImgEdit cases and preserve the original seed for each case. See [ImgEdit evaluation](../../../../evaluation/imgedit/README.md).
