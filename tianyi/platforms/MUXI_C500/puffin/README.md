# Puffin Base on MetaX C500

Puffin estimates camera roll, pitch and field of view from one image.
The [camera branch](../../../models/puffin/README.md) takes a square center
crop, resizes it to 512 × 512 and decodes up to 256 tokens greedily.
The model and output head use BF16.

## Inference

Build the [C500 image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads
[Puffin Base](https://huggingface.co/KangLiao/Puffin/tree/b56171f03e35a0be50b8d8b09dc4ccd09aa679ec)
and the RADIO and Qwen configuration files from Hugging Face.

Example input · [castle.jpg](../../../models/puffin/castle.jpg)

```bash
bash tianyi/platforms/MUXI_C500/puffin/run.sh \
  --image /workspace/tianyi/models/puffin/castle.jpg \
  --output /outputs/puffin/camera.json
```

## Evaluation

Run the [Puffin-Und camera benchmark](../../../../evaluation/puffin_und/README.md)
on the same three images as A100.

```bash
python3 -m evaluation.puffin_und.evaluate_MUXIC500
```
