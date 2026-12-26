# InstructPix2Pix on MetaX C500

InstructPix2Pix edits a source image from a written instruction without a mask.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
Place a source photo in `outputs/input.jpg`. The first run downloads the
[InstructPix2Pix checkpoint](https://huggingface.co/timbrooks/instruct-pix2pix/tree/31519b5cb02a7fd89b906d88731cd4d6a7bbf88d) from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/instruct_pix2pix/run.sh \
  --image /outputs/input.jpg --prompt 'Turn the summer landscape into a snowy winter scene.' \
  --seed 42 --output /outputs/result.png
```

The FP16 pipeline takes the original RGB image and runs ten Euler ancestral
steps with text guidance 7 and image guidance 1. For large images, the VAE
processes attention queries in blocks, keeping all keys and values.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 source images and instructions with seeds 42–91. The judge scores each edit on three dimensions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model instruct_pix2pix
```
