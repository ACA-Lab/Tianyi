# Kolors Inpainting on MetaX C500

[Kolors Inpainting](https://huggingface.co/Kwai-Kolors/Kolors-Inpainting/tree/3bb98b424c9aa02d11164bf78904a3e7fba17c09)
replaces the background of a photo. [RMBG-2.0](https://huggingface.co/1038lab/RMBG-2.0/tree/1cd4787601caeb4c8e826dba7ea8e2163b5208df)
predicts the mask on CPU. Kolors uses the [author's settings](https://github.com/Kwai-Kolors/Kolors/blob/038818d244ed103056abd10f429729a26af4d239/inpainting/sample_inpainting.py)
with 25 Euler steps, guidance 6 and strength 0.999 at 768 × 1024.
The FP16 pipeline runs VAE encoding and decoding in FP32, as on A100.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference) and set `MUXI_RENDER_DEVICE` to the allocated card's render node. The launcher downloads the weights on first use.

Example input · [castle.jpg](../../../models/kolors_inpainting/castle.jpg)

```bash
bash tianyi/platforms/MUXI_C500/kolors_inpainting/run.sh \
  --image /workspace/tianyi/models/kolors_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/kolors_inpainting/example.png
```

## Evaluation

Run [ImgEdit](../../../../evaluation/imgedit/README.md) on the 50 fixed
source images and instructions with CPU seeds 42–91. The Judge scores all
50 edits on the same three dimensions as A100.

```bash
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model kolors_inpainting
```
