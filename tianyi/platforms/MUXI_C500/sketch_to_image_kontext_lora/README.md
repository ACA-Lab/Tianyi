# Sketch to Image Kontext LoRA on MetaX C500

This Kontext adapter turns a line drawing into a photograph while following the contours of the sketch.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
Place a source photo in `outputs/input.jpg`. The first run downloads [FLUX.1 Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev)
from ModelScope and the [adapter](https://huggingface.co/gokaygokay/Sketch-to-Image-Kontext-Dev-LoRA) from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/sketch_to_image_kontext_lora/run.sh \
  --image /outputs/input.jpg --prompt 'Use warm oak for the table and linen for the curtains.' \
  --seed 42 --output /outputs/result.png
```

The pipeline center-crops the input to 512×512 and samples in BF16 with 28 steps and guidance 3.5. The adapter prefix is added automatically.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs the 50 fixed edits and scores each output against the source and instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model sketch_to_image_kontext_lora
```
