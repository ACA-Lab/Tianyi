# InstructPix2Pix on MetaX C500

InstructPix2Pix edits a source image from a written instruction without a mask.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
Place a source photo in `outputs/input.jpg`. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/instruct_pix2pix/run.sh \
  --image /outputs/input.jpg --prompt 'Turn the summer landscape into a snowy winter scene.' \
  --seed 42 --output /outputs/result.png
```

The FP16 pipeline keeps the input resolution and runs ten Euler ancestral steps with text guidance 7 and image guidance 1. For large images the VAE splits attention queries into blocks and keeps all keys and values.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 source images and instructions with seeds 42–91. The judge scores each edit on three dimensions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model instruct_pix2pix
```
